"""Multi-GPU NCCL check for this image, run by tests/nccl/run.sh under torchrun.

    torchrun --standalone --nproc_per_node=NGPUS tests/nccl/nccl_check.py

One process per GPU. Every collective PyTorch uses (all_reduce with each
dtype and reduction, broadcast, reduce, all_gather, reduce_scatter,
all_to_all, send/recv) runs on all GPUs and is checked for the exact
expected result. Rank 0 also reports which libnccl each process loaded (it
should be the base image's, not a pip wheel's) and the all_reduce and
all_gather bus bandwidth, computed the way nccl-tests reports it so the two
can be compared. Exits 1 if any check fails.

--backend gloo --device cpu runs the same checks on CPUs, to test this script
on a machine without GPUs.
"""
import argparse
import datetime
import os
import socket
import sys
import time

import torch
import torch.distributed as dist

# Checks the gloo backend (CPU-only dry runs) can't do; on NCCL every one runs.
GLOO_UNSUPPORTED = set()

# torch 2.14 renamed these two (the old names still work, with a warning).
all_gather_single = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
reduce_scatter_single = getattr(dist, "reduce_scatter_single", None) or dist.reduce_scatter_tensor


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", default="nccl", choices=["nccl", "gloo"])
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--elements", type=int, default=262147,
                    help="elements per rank in the correctness checks (odd on purpose)")
    ap.add_argument("--max-mb", type=int, default=1024, help="largest bandwidth message, MiB")
    ap.add_argument("--iters", type=int, default=20, help="timed iterations per bandwidth size")
    return ap.parse_args()


def loaded_nccl():
    with open("/proc/self/maps") as fh:
        return sorted({line.split()[-1] for line in fh if "/libnccl.so" in line})


class Run:
    def __init__(self, opts):
        self.opts = opts
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", 0))
        self.dev = torch.device("cuda", local) if opts.device == "cuda" else torch.device("cpu")
        self.results = []  # (name, "PASS" | "FAIL" | "SKIP", detail)

    def say(self, *args):
        if self.rank == 0:
            print(*args, flush=True)

    def sync(self):
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)

    def full(self, n, value, dtype=torch.float32):
        return torch.full((n,), value, dtype=dtype, device=self.dev)

    def check(self, name, fn):
        """Run fn() on every rank; it returns True when this rank's result is right."""
        if self.opts.backend == "gloo" and name in GLOO_UNSUPPORTED:
            self.results.append((name, "SKIP", "not supported by gloo"))
            return
        detail = ""
        try:
            ok = bool(fn())
            self.sync()
        except Exception as exc:  # report it and carry on with the other checks
            ok, detail = False, f"{type(exc).__name__}: {(str(exc).splitlines() or [''])[0][:160]}"
        outcomes = [None] * self.world
        dist.all_gather_object(outcomes, (ok, detail))
        bad = [f"rank {r}: {why or 'wrong result'}" for r, (good, why) in enumerate(outcomes) if not good]
        self.results.append((name, "FAIL" if bad else "PASS", "; ".join(bad)))

    # --- correctness ----------------------------------------------------------
    def collectives(self):
        r, w, n = self.rank, self.world, self.opts.elements
        tri = w * (w + 1) // 2  # sum of (rank + 1) over all ranks
        ReduceOp = dist.ReduceOp

        def all_reduce(dtype, op, value, expected):
            def fn():
                t = self.full(n, value, dtype)
                dist.all_reduce(t, op=op)
                return torch.equal(t, torch.full_like(t, expected))
            return fn

        dtypes = [torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int32, torch.int64]
        for dtype in dtypes:
            self.check(f"all_reduce sum {str(dtype).split('.')[1]}", all_reduce(dtype, ReduceOp.SUM, r + 1, tri))
        self.check("all_reduce max", all_reduce(torch.float32, ReduceOp.MAX, r, w - 1))
        self.check("all_reduce min", all_reduce(torch.float32, ReduceOp.MIN, r, 0))
        self.check("all_reduce product", all_reduce(torch.float32, ReduceOp.PRODUCT, 2, 2 ** w))
        self.check("all_reduce avg", all_reduce(torch.float32, ReduceOp.AVG, r, (w - 1) / 2))

        def broadcast():
            ok = True
            for root in range(w):
                t = self.full(n, r * 10 + 7)
                dist.broadcast(t, src=root)
                ok &= torch.equal(t, torch.full_like(t, root * 10 + 7))
            return ok
        self.check("broadcast from every rank", broadcast)

        def reduce():
            t = self.full(n, r + 1)
            dist.reduce(t, dst=0)
            return r != 0 or torch.equal(t, torch.full_like(t, tri))
        self.check("reduce to rank 0", reduce)

        expected_gather = torch.arange(w, dtype=torch.float32, device=self.dev).repeat_interleave(n)

        def all_gather_one_tensor():
            out = torch.empty(w * n, device=self.dev)
            all_gather_single(out, self.full(n, r))
            return torch.equal(out, expected_gather)
        self.check("all_gather (one tensor)", all_gather_one_tensor)

        def all_gather_list():
            outs = [torch.empty(n, device=self.dev) for _ in range(w)]
            dist.all_gather(outs, self.full(n, r))
            return all(torch.equal(o, torch.full_like(o, i)) for i, o in enumerate(outs))
        self.check("all_gather (list)", all_gather_list)

        def reduce_scatter_one_tensor():
            # chunk j of every rank's input holds (rank + 1) * (j + 1)
            chunks = torch.arange(1, w + 1, dtype=torch.float32, device=self.dev).repeat_interleave(n)
            out = torch.empty(n, device=self.dev)
            reduce_scatter_single(out, chunks * (r + 1))
            return torch.equal(out, torch.full_like(out, tri * (r + 1)))
        self.check("reduce_scatter (one tensor)", reduce_scatter_one_tensor)

        def all_to_all_single():
            # rank r sends chunk j = r * w + j to rank j, so it receives i * w + r from rank i
            inp = (r * w + torch.arange(w, dtype=torch.float32, device=self.dev)).repeat_interleave(n)
            out = torch.empty_like(inp)
            dist.all_to_all_single(out, inp)
            want = (torch.arange(w, dtype=torch.float32, device=self.dev) * w + r).repeat_interleave(n)
            return torch.equal(out, want)
        self.check("all_to_all_single", all_to_all_single)

        def send_recv_ring():
            send, recv = self.full(n, r), torch.empty(n, device=self.dev)
            ops = [dist.P2POp(dist.isend, send, (r + 1) % w), dist.P2POp(dist.irecv, recv, (r - 1) % w)]
            for req in dist.batch_isend_irecv(ops):
                req.wait()
            return torch.equal(recv, torch.full_like(recv, (r - 1) % w))
        self.check("send/recv ring", send_recv_ring)

        self.check("barrier", lambda: dist.barrier() is None)

    # --- bandwidth --------------------------------------------------------------
    def bandwidth(self):
        w = self.world
        sizes, mb = [], 1
        while mb <= self.opts.max_mb:
            sizes.append(mb * 2 ** 20)
            mb *= 2
        rows = {"all_reduce": [], "all_gather": []}
        for kind, factor in (("all_reduce", 2 * (w - 1) / w), ("all_gather", (w - 1) / w)):
            for nbytes in sizes:
                count = nbytes // 4 // w * w  # float32 elements, divisible by the world size
                try:
                    if kind == "all_reduce":
                        buf = torch.zeros(count, device=self.dev)
                        op = lambda: dist.all_reduce(buf)
                    else:  # like nccl-tests, the size is the gathered output
                        out = torch.empty(count, device=self.dev)
                        inp = torch.zeros(count // w, device=self.dev)
                        op = lambda: all_gather_single(out, inp)
                    for _ in range(5):
                        op()
                    self.sync()
                    start = time.perf_counter()
                    for _ in range(self.opts.iters):
                        op()
                    self.sync()
                    elapsed = (time.perf_counter() - start) / self.opts.iters
                except torch.cuda.OutOfMemoryError:
                    self.say(f"  {kind}: stopped at {nbytes >> 20} MiB (out of GPU memory)")
                    break
                slowest = torch.tensor([elapsed], dtype=torch.float64, device=self.dev)
                dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
                t = slowest.item()
                algbw = count * 4 / t / 1e9
                rows[kind].append((count * 4, t, algbw, algbw * factor))
                buf = out = inp = None
        return rows


def main():
    opts = parse_args()
    timeout = datetime.timedelta(minutes=5)  # a hung collective fails instead of hanging forever
    if opts.device == "cuda":
        local = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local)
        dist.init_process_group(opts.backend, timeout=timeout, device_id=torch.device("cuda", local))
    else:
        dist.init_process_group(opts.backend, timeout=timeout)
    run = Run(opts)

    info = {"rank": run.rank, "host": socket.gethostname()}
    if run.dev.type == "cuda":
        props = torch.cuda.get_device_properties(run.dev)
        info.update(gpu=props.name, cap=f"{props.major}.{props.minor}",
                    mem=f"{props.total_memory / 2 ** 30:.0f} GiB", uuid=str(getattr(props, "uuid", "")))
    info["libnccl"] = loaded_nccl()
    infos = [None] * run.world
    dist.all_gather_object(infos, info)

    run.say(f"torch {torch.__version__} (CUDA {torch.version.cuda}), backend {opts.backend}, "
            f"{run.world} processes")
    if run.dev.type == "cuda":
        run.say(f"NCCL version reported by torch: {'.'.join(map(str, torch.cuda.nccl.version()))}")
    for i in infos:
        gpu = f"{i['gpu']} (sm {i['cap']}, {i['mem']}, {i['uuid'][:13]})" if "gpu" in i else "cpu"
        run.say(f"  rank {i['rank']} on {i['host']}: {gpu}; libnccl: {', '.join(i['libnccl']) or 'none loaded'}")

    if opts.backend == "nccl":
        def image_nccl():
            libs = loaded_nccl()
            return bool(libs) and not any("site-packages" in p for p in libs)
        run.check("uses the image's libnccl, not a pip wheel's", image_nccl)

    run.collectives()
    width = max(len(name) for name, _, _ in run.results)
    run.say("\nCorrectness:")
    for name, result, detail in run.results:
        run.say(f"  {name:<{width}}  {result}" + (f"  ({detail})" if detail else ""))

    run.say("\nBandwidth (slowest rank; busbw as nccl-tests computes it):")
    rows = run.bandwidth()
    for kind, table in rows.items():
        run.say(f"  {kind}:")
        run.say(f"    {'size':>10}  {'time (us)':>10}  {'algbw GB/s':>10}  {'busbw GB/s':>10}")
        for nbytes, t, algbw, busbw in table:
            size = f"{nbytes / 2 ** 20:.0f} MiB"
            run.say(f"    {size:>10}  {t * 1e6:>10.1f}  {algbw:>10.2f}  {busbw:>10.2f}")

    failed = [name for name, result, _ in run.results if result == "FAIL"]
    run.say("\nPyTorch NCCL check: " + ("PASS" if not failed else f"FAIL ({len(failed)} checks: {', '.join(failed)})"))
    dist.destroy_process_group()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
