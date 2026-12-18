#!/usr/bin/env python3
"""Write placeholder wheels for the CUDA libraries a pip-installed PyTorch
expects, when the NVIDIA base image already provides them.

PyTorch's wheels depend on nvidia-* / cuda-toolkit pip packages that carry
their own copies of cuDNN, NCCL, cuBLAS... (several GB). In an image that
already has NVIDIA's libraries on the loader path, torch loads those instead,
but pip and uv still see the requirements as unmet: `pip check` complains and
installing anything that depends on torch pulls the real wheels back in.

This script reads the requirements of an installed distribution (default:
torch) and, for each CUDA/NVIDIA one, writes a metadata-only wheel at the
pinned version plus a `+system` local label (PEP 440: `==9.24.0.43` matches
`9.24.0.43+system`). The stubs contain no files, so torch keeps resolving the
libraries through the dynamic loader. Before writing a stub it checks that the
libraries it stands for load, and for cuDNN and NCCL that the system version
is not older than the pin. Anything it doesn't recognise is an error.

Run it with the interpreter of the target environment. Standard library only.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import importlib.metadata as md
import re
import sys
import zipfile
from pathlib import Path

# Requirement name -> shared libraries (SONAMEs) it provides. For
# cuda-toolkit the extras name the components; nvtx is header-only.
CUDA_TOOLKIT_EXTRAS = {
    "cublas": ["libcublas.so.13", "libcublasLt.so.13"],
    "cudart": ["libcudart.so.13"],
    "cufft": ["libcufft.so.12"],
    "cufile": ["libcufile.so.0"],
    "cupti": ["libcupti.so.13"],
    "curand": ["libcurand.so.10"],
    "cusolver": ["libcusolver.so.12"],
    "cusparse": ["libcusparse.so.12"],
    "nvjitlink": ["libnvJitLink.so.13"],
    "nvrtc": ["libnvrtc.so.13"],
    "nvtx": [],
}
PACKAGES = {
    "nvidia-cudnn-cu13": ["libcudnn.so.9"],
    "nvidia-nccl-cu13": ["libnccl.so.2"],
    "nvidia-cusparselt-cu13": ["libcusparseLt.so.0"],
    "nvidia-nvshmem-cu13": ["libnvshmem_host.so.3"],
    "nvidia-cublas": ["libcublas.so.13", "libcublasLt.so.13"],
    "nvidia-cusolver": ["libcusolver.so.12"],
}
REQ_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[(?P<extras>[^\]]*)\])?\s*"
    r"(?P<spec>[^;]*?)\s*(?:;\s*(?P<marker>.*))?$"
)


class StubError(Exception):
    pass


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def system_version(soname: str) -> tuple[int, ...] | None:
    """Version of libraries that report one without a GPU (cuDNN, NCCL, CUDA
    runtime, cuBLAS); None for the rest, which are only checked to load."""
    lib = ctypes.CDLL(soname)
    out = ctypes.c_int()
    if soname.startswith("libcudnn.so"):
        lib.cudnnGetVersion.restype = ctypes.c_size_t
        v = lib.cudnnGetVersion()  # e.g. 92400
        return (v // 10000, v % 10000 // 100, v % 100)
    if soname.startswith("libnccl.so"):
        lib.ncclGetVersion(ctypes.byref(out))  # e.g. 23007
        v = out.value
        return (v // 10000, v % 10000 // 100, v % 100)
    if soname.startswith("libcudart.so"):
        lib.cudaRuntimeGetVersion(ctypes.byref(out))  # e.g. 13030
        return (out.value // 1000, out.value % 1000 // 10)
    if soname.startswith("libcublas.so"):
        parts = []
        for prop in (0, 1):  # MAJOR_VERSION, MINOR_VERSION
            lib.cublasGetProperty(prop, ctypes.byref(out))
            parts.append(out.value)
        return tuple(parts)
    return None


def check_libraries(name: str, pinned: str, sonames: list[str]) -> list[str]:
    found = []
    for soname in sonames:
        try:
            actual = system_version(soname)
        except OSError as exc:
            raise StubError(f"{name}: system library {soname} not loadable: {exc}") from exc
        if actual is not None:
            # Compare only as many fields as the library reports.
            want = tuple(int(x) for x in pinned.split(".")[: len(actual)])
            if actual[0] != want[0] or actual < want:
                raise StubError(
                    f"{name}=={pinned}: system {soname} is {'.'.join(map(str, actual))}, "
                    "too old or a different major version"
                )
            found.append(f"{soname} {'.'.join(map(str, actual))}")
        else:
            found.append(soname)
    return found


def stub_wheel(out: Path, name: str, version: str, extras: list[str], summary: str) -> Path:
    dist = re.sub(r"[-_.]+", "_", name).lower()
    info = f"{dist}-{version}.dist-info"
    files = {
        f"{info}/METADATA": (
            "Metadata-Version: 2.1\n"
            f"Name: {name}\nVersion: {version}\nSummary: {summary}\n"
            + "".join(f"Provides-Extra: {e}\n" for e in extras)
        ),
        f"{info}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: make_system_stubs\n"
            "Root-Is-Purelib: true\nTag: py3-none-any\n"
        ),
    }
    record = []
    for path, text in files.items():
        data = text.encode()
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record.append(f"{path},sha256={digest},{len(data)}")
    record.append(f"{info}/RECORD,,")
    files[f"{info}/RECORD"] = "\n".join(record) + "\n"
    wheel = out / f"{dist}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as zf:
        for path, text in files.items():
            zf.writestr(zipfile.ZipInfo(path, date_time=(2000, 1, 1, 0, 0, 0)), text)
    return wheel


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--for", dest="dist", default="torch", help="installed distribution to cover")
    ap.add_argument("--out", required=True, type=Path, help="directory for the stub wheels")
    opts = ap.parse_args(argv)
    opts.out.mkdir(parents=True, exist_ok=True)
    try:
        requirements = md.requires(opts.dist) or []
    except md.PackageNotFoundError:
        print(f"make_system_stubs: {opts.dist} is not installed in {sys.prefix}", file=sys.stderr)
        return 2

    planned = []  # validate everything before writing anything
    try:
        for req in requirements:
            m = REQ_RE.match(req.strip())
            if not m:
                raise StubError(f"cannot parse requirement {req!r}")
            name = normalize(m["name"])
            marker = m["marker"] or ""
            if "extra ==" in marker:
                continue  # optional extras of torch itself
            if name != "cuda-toolkit" and name not in PACKAGES:
                if name.startswith(("nvidia-", "cuda-toolkit")):
                    raise StubError(f"{name}: no mapping to system libraries; add it to PACKAGES")
                continue  # ordinary dependency (filelock, triton, cuda-bindings...)
            spec = m["spec"].replace(" ", "")
            if not spec.startswith("==") or "," in spec:
                raise StubError(f"{name}: expected an exact == pin, got {spec!r}")
            pinned = spec[2:]
            extras = [e.strip() for e in (m["extras"] or "").split(",") if e.strip()]
            if name == "cuda-toolkit":
                unknown = [e for e in extras if e not in CUDA_TOOLKIT_EXTRAS]
                if unknown:
                    raise StubError(f"cuda-toolkit: no mapping for extras {unknown}")
                sonames = [s for e in extras for s in CUDA_TOOLKIT_EXTRAS[e]]
            else:
                sonames = PACKAGES[name]
            found = check_libraries(name, pinned, sonames)
            planned.append((name, pinned, extras, ", ".join(found) or "headers only"))
    except StubError as exc:
        print(f"make_system_stubs: error: {exc}", file=sys.stderr)
        return 2
    if not planned:
        print(f"make_system_stubs: {opts.dist} has no CUDA requirements to stub", file=sys.stderr)
        return 2
    for name, pinned, extras, found in planned:
        summary = (f"Placeholder: {opts.dist}'s {name}=={pinned} is provided by the "
                   f"base image's system libraries ({found})")
        wheel = stub_wheel(opts.out, name, f"{pinned}+system", extras, summary)
        print(f"[stub] {wheel.name}: {found}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
