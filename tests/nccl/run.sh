#!/bin/bash
# Multi-GPU NCCL test for ghcr.io/ucsd-ets/parasol-nvidia-dl. In a pod with 2+ GPUs:
#
#     bash tests/nccl/run.sh
#
#   1. Reports the GPUs, driver, topology and NCCL settings, and stops or warns
#      on known trouble: fewer than 2 GPUs, GPUs older than Turing (CUDA 13
#      dropped them), a small /dev/shm.
#   2. Runs nccl_check.py under torchrun, one process per GPU: every NCCL
#      collective is checked for the right answer, the loaded libnccl must be
#      the image's, and all_reduce/all_gather bandwidth is measured. NCCL's
#      INFO log is kept per process and summarized (version, transports, WARNs).
#   3. Builds NVIDIA's nccl-tests (NCCL_TESTS_REF) against the image's NCCL and
#      runs all_reduce_perf and all_gather_perf: the baseline for step 2.
#
# Everything is logged to ./nccl-check-<time>/run.log (OUT=dir to change).
#   NGPUS=n            use the first n GPUs (default: all of them)
#   SKIP_NCCL_TESTS=1  skip step 3
#   DRY_RUN=1          no GPUs needed: step 2 runs on CPUs with gloo, and
#                      step 3 only builds; for testing this script
set -uo pipefail

NCCL_TESTS_REF=v2.22.0
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="$(realpath -m "${OUT:-$PWD/nccl-check-$(date +%Y%m%d-%H%M%S)}")"
mkdir -p "$out" || exit 1

status=0
fail() { echo "FAIL: $*"; status=1; }
warn() { echo "WARNING: $*"; }
section() { printf '\n=== %s ===\n' "$*"; }

main() {
    section "Environment"
    echo "host $(hostname), $(nproc) CPUs, $(date -u +%FT%TZ)"
    env | grep -E '^(CUDA|NCCL|CUDNN|NVIDIA_[A-Z_]*)_VERSION=' | sort | tr '\n' ' '; echo
    echo "NCCL settings: $(env | grep -E '^NCCL_' | grep -v '^NCCL_VERSION=' | sort | tr '\n' ' ')"
    echo "python3 $(command -v python3), torchrun $(command -v torchrun)"
    # NVIDIA's startup check (/etc/shinit_v2) turns forward compatibility on by
    # pointing /usr/local/cuda/compat/lib, which is always on LD_LIBRARY_PATH,
    # at the bundled driver libraries; _CUDA_COMPAT_STATUS is its verdict.
    if [[ -L /usr/local/cuda/compat/lib ]]; then
        echo "CUDA forward compatibility: on (the image's bundled driver libraries are in use)"
    else
        echo "CUDA forward compatibility: off${_CUDA_COMPAT_STATUS:+ ($_CUDA_COMPAT_STATUS)}"
    fi
    shm_mb=$(( $(df -k --output=size /dev/shm 2>/dev/null | tail -1) / 1024 ))
    echo "/dev/shm: ${shm_mb} MB"
    (( shm_mb >= 1024 )) || warn "/dev/shm is under 1 GB. NCCL uses it when GPUs can't talk directly (P2P), and fails with 'unhandled system error' when it fills up."
    echo "RDMA devices: $(ls /dev/infiniband 2>/dev/null | tr '\n' ' ' || true)$([[ -d /dev/infiniband ]] || echo 'none (fine within one pod)')"

    gencode=""
    if [[ -n "${DRY_RUN:-}" ]]; then
        NGPUS=${NGPUS:-2}
        gencode="-gencode=arch=compute_75,code=sm_75"
        echo "DRY_RUN: $NGPUS CPU processes with gloo; nccl-tests is built but not run"
    else
        if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L >/dev/null 2>&1; then
            fail "no GPUs visible in this pod; launch it with -g 2 or more"
            return 1
        fi
        mapfile -t gpus < <(nvidia-smi --query-gpu=index,name,compute_cap,memory.total,pci.bus_id --format=csv,noheader)
        echo "driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1), ${#gpus[@]} GPUs:"
        printf '  %s\n' "${gpus[@]}"
        NGPUS=${NGPUS:-${#gpus[@]}}
        if (( NGPUS < 2 )); then
            fail "a multi-GPU test needs 2 or more GPUs, and $NGPUS is selected; launch the pod with -g 2 or more"
            return 1
        fi
        if (( NGPUS > ${#gpus[@]} )); then
            fail "NGPUS=$NGPUS, but only ${#gpus[@]} GPUs are visible"
            return 1
        fi
        (( NGPUS == ${#gpus[@]} )) || export CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((NGPUS - 1)))"
        caps=""
        for g in "${gpus[@]:0:NGPUS}"; do
            IFS=, read -r idx name cap _ <<< "$g"
            cap=${cap// /}
            if awk -v c="$cap" 'BEGIN { exit !(c < 7.5) }'; then
                fail "GPU $idx ($name) is compute capability $cap; CUDA 13 needs 7.5 (Turing) or newer"
            fi
            caps+=" ${cap/./}"
        done
        (( status == 0 )) || return 1
        for c in $(tr ' ' '\n' <<< "$caps" | sort -u); do
            gencode+=" -gencode=arch=compute_$c,code=sm_$c"
        done
        echo "topology (nvidia-smi topo -m):"
        nvidia-smi topo -m | sed 's/^/  /'
    fi

    section "PyTorch collectives on $NGPUS $([[ -n "${DRY_RUN:-}" ]] && echo CPU processes || echo GPUs)"
    args=()
    [[ -z "${DRY_RUN:-}" ]] || args=(--backend gloo --device cpu --max-mb 8 --iters 3)
    rm -f "$out"/nccl-debug.*.log
    NCCL_DEBUG=INFO NCCL_DEBUG_FILE="$out/nccl-debug.%h.%p.log" \
        timeout 20m torchrun --standalone --nproc_per_node="$NGPUS" "$here/nccl_check.py" "${args[@]}"
    rc=$?
    (( rc == 0 )) || fail "the PyTorch check exited with $rc"

    if [[ -z "${DRY_RUN:-}" ]]; then
        section "What NCCL did (NCCL_DEBUG=INFO logs: $out/nccl-debug.*.log)"
        logs=("$out"/nccl-debug.*.log)
        if [[ -e "${logs[0]}" ]]; then
            echo "version: $(grep -h -m1 -o 'NCCL version [^ ]*' "${logs[@]}" | head -1)"
            echo "transports between GPUs (channel count):"
            grep -h -o -E 'via (P2P|SHM|NET)[^ ]*' "${logs[@]}" | sort | uniq -c | sed 's/^/  /'
            echo "network/plugins:"
            grep -h -E 'NET/Plugin|Using network|NET/(IB|Socket)|nccl-net' "${logs[@]}" | sed -E 's/^.*NCCL INFO //' | sort -u | head -8 | sed 's/^/  /'
            if grep -q -h ' NCCL WARN ' "${logs[@]}"; then
                echo "warnings:"
                grep -h ' NCCL WARN ' "${logs[@]}" | sed -E 's/^.*NCCL WARN //' | sort | uniq -c | head -15 | sed 's/^/  /'
            else
                echo "warnings: none"
            fi
        else
            warn "NCCL wrote no debug log (did it initialize at all?)"
        fi
    fi

    if [[ -z "${SKIP_NCCL_TESTS:-}" ]]; then
        section "NVIDIA nccl-tests $NCCL_TESTS_REF, built against the image's NCCL"
        src="${TMPDIR:-/tmp}/nccl-tests-$NCCL_TESTS_REF-$(id -u)"
        if [[ ! -x "$src/build/all_reduce_perf" ]]; then
            rm -rf "$src"
            if ! git clone -q --depth 1 --branch "$NCCL_TESTS_REF" https://github.com/NVIDIA/nccl-tests "$src"; then
                fail "couldn't clone nccl-tests (no network?); rerun with SKIP_NCCL_TESTS=1 to skip it"
                return 1
            fi
            echo "building in $src (log: $out/nccl-tests-build.log)"
            if ! make -C "$src" -j"$(nproc)" MPI=0 NVCC_GENCODE="${gencode# }" > "$out/nccl-tests-build.log" 2>&1; then
                tail -15 "$out/nccl-tests-build.log"
                fail "building nccl-tests (see $out/nccl-tests-build.log)"
                return 1
            fi
        fi
        echo "linked against: $(ldd "$src/build/all_reduce_perf" | grep -o '/[^ ]*libnccl[^ ]*')"
        if [[ -z "${DRY_RUN:-}" ]]; then
            for t in all_reduce_perf all_gather_perf; do
                echo; echo "$t -b 8M -e 1G -f 2 -g $NGPUS:"
                timeout 20m "$src/build/$t" -b 8M -e 1G -f 2 -g "$NGPUS" | tee "$out/$t.txt"
                rc=${PIPESTATUS[0]}
                (( rc == 0 )) || fail "$t exited with $rc"
                grep -q 'Out of bounds values : 0 OK' "$out/$t.txt" || fail "$t reported wrong results"
            done
        fi
    fi
    return $status
}

main 2>&1 | tee "$out/run.log"
status=${PIPESTATUS[0]}
grep -q '^FAIL: ' "$out/run.log" && status=1
{
    section "Result"
    if (( status == 0 )); then echo "PASS"; else echo "FAIL: see the FAIL lines above"; fi
    echo "Everything is in $out (run.log, NCCL debug logs, nccl-tests output)."
} | tee -a "$out/run.log"
exit $status
