# Sourced, not run: from /etc/bash.bashrc (so terminals, ssh sessions and
# every bash script, through the base image's BASH_ENV) and from
# start-notebook.sh (so the Jupyter server and its kernels).
#
# A container sees every core of its node, not its CPU limit, so OpenMP,
# OpenBLAS and MKL each start one thread per node core: on a 128-core node
# with a 4-CPU limit that's 128 threads fighting over 4 CPUs, which is slower
# than 4. This sets the usual thread-count variables to the container's CPU
# quota, rounded up: the limit Kubernetes, `docker run --cpus` and the like
# put in the container's cgroup (v2 cpu.max, else v1 cfs_quota_us). Without a
# quota nothing is set, and values already set are left alone.
# (POSIX sh; safe under `set -eu`, which BASH_ENV can run it with.)
_parasol_q= _parasol_p=
if [ -r /sys/fs/cgroup/cpu.max ]; then
    # "<quota> <period>", or "max <period>" without a limit
    read -r _parasol_q _parasol_p < /sys/fs/cgroup/cpu.max || :
elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]; then
    # quota is -1 without a limit
    read -r _parasol_q < /sys/fs/cgroup/cpu/cpu.cfs_quota_us || :
    read -r _parasol_p < /sys/fs/cgroup/cpu/cpu.cfs_period_us || :
fi
case "${_parasol_q}:${_parasol_p}" in
    :* | *: | *[!0-9:]* | 0* | *:0*) ;;
    *)
        _parasol_q=$(( (_parasol_q + _parasol_p - 1) / _parasol_p ))
        export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${_parasol_q}}"
        export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${_parasol_q}}"
        export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${_parasol_q}}"
        ;;
esac
unset _parasol_q _parasol_p
