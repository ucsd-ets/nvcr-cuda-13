"""Tests for make_system_stubs.py. Run: python3 -m unittest discover -s scripts

The library probes are faked, so these run without NVIDIA libraries or a GPU.
"""

import base64
import contextlib
import hashlib
import importlib.metadata
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import make_system_stubs as mss

LINUX = '; platform_system == "Linux"'
# torch 2.14.1's requirements, as importlib.metadata reports them.
TORCH_2_14_1 = [
    "filelock", "typing-extensions>=4.10.0", "setuptools>=77.0.3", "sympy>=1.13.3",
    "networkx>=2.5.1", "jinja2", "fsspec>=0.8.5",
    "cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.0.3" + LINUX,
    "cuda-bindings<14,>=13.0.3" + LINUX,
    "nvidia-cudnn-cu13==9.24.0.43" + LINUX,
    "nvidia-cusparselt-cu13==0.8.1" + LINUX,
    "nvidia-nccl-cu13==2.30.7" + LINUX,
    "nvidia-nvshmem-cu13==3.4.5" + LINUX,
    "triton~=3.8.0" + LINUX,
    'optree>=0.13.0; extra == "optree"',
    'pyyaml; extra == "pyyaml"',
]
# What the cuda-dl-base 26.07 image reports.
BASE_VERSIONS = {
    "libcudnn.so.9": (9, 24, 0),
    "libnccl.so.2": (2, 30, 7),
    "libcudart.so.13": (13, 3),
    "libcublas.so.13": (13, 6),
}


def fake_probe(versions, missing=()):
    def probe(soname):
        if soname in missing:
            raise OSError(f"{soname}: cannot open shared object file")
        return versions.get(soname)
    return probe


class StubTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "wheels"

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, requirements, versions=BASE_VERSIONS, missing=()):
        if isinstance(requirements, Exception):
            requires = mock.Mock(side_effect=requirements)
        else:
            requires = mock.Mock(return_value=requirements)
        err = io.StringIO()
        with mock.patch.object(mss.md, "requires", requires), \
             mock.patch.object(mss, "system_version", fake_probe(versions, missing)), \
             contextlib.redirect_stderr(err):
            code = mss.main(["--out", str(self.out)])
        return code, err.getvalue()

    def wheels(self):
        return sorted(p.name for p in self.out.glob("*.whl")) if self.out.exists() else []

    def test_torch_2_14_1_on_the_base_image(self):
        code, err = self.run_main(TORCH_2_14_1)
        self.assertEqual(code, 0, err)
        self.assertEqual(self.wheels(), [
            "cuda_toolkit-13.0.3+system-py3-none-any.whl",
            "nvidia_cudnn_cu13-9.24.0.43+system-py3-none-any.whl",
            "nvidia_cusparselt_cu13-0.8.1+system-py3-none-any.whl",
            "nvidia_nccl_cu13-2.30.7+system-py3-none-any.whl",
            "nvidia_nvshmem_cu13-3.4.5+system-py3-none-any.whl",
        ])
        self.assertIn("libnccl.so.2 2.30.7", err)

    def test_wheels_are_metadata_only_and_valid(self):
        self.run_main(TORCH_2_14_1)
        with zipfile.ZipFile(self.out / "cuda_toolkit-13.0.3+system-py3-none-any.whl") as zf:
            names = sorted(zf.namelist())
            self.assertEqual(names, [f"cuda_toolkit-13.0.3+system.dist-info/{n}"
                                     for n in ("METADATA", "RECORD", "WHEEL")])
            meta = zf.read(names[0]).decode()
            record = zf.read(names[1]).decode()
            for line in record.splitlines():
                path, digest, size = line.split(",")
                if path.endswith("RECORD"):
                    continue
                data = zf.read(path)
                want = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                self.assertEqual(digest, f"sha256={want}")
                self.assertEqual(int(size), len(data))
        self.assertIn("Version: 13.0.3+system\n", meta)
        self.assertIn("Placeholder:", meta)
        for extra in ("cublas", "cudart", "nvrtc", "nvtx"):
            self.assertIn(f"Provides-Extra: {extra}\n", meta)

    def test_newer_system_minor_is_fine(self):
        code, err = self.run_main(TORCH_2_14_1, {**BASE_VERSIONS, "libcudnn.so.9": (9, 28, 1)})
        self.assertEqual(code, 0, err)

    def assertRefused(self, code, err, message):
        self.assertEqual(code, 2)
        self.assertIn(message, err)
        self.assertEqual(self.wheels(), [], "nothing may be written on refusal")

    def test_refuses_older_system_cudnn(self):
        code, err = self.run_main(TORCH_2_14_1, {**BASE_VERSIONS, "libcudnn.so.9": (9, 20, 0)})
        self.assertRefused(code, err, "too old")

    def test_refuses_older_cuda_runtime(self):
        reqs = [r.replace("==13.0.3", "==13.4.0") for r in TORCH_2_14_1]
        code, err = self.run_main(reqs)
        self.assertRefused(code, err, "libcudart.so.13 is 13.3")

    def test_refuses_different_major(self):
        code, err = self.run_main(TORCH_2_14_1, {**BASE_VERSIONS, "libnccl.so.2": (3, 0, 0)})
        self.assertRefused(code, err, "different major")

    def test_refuses_missing_library(self):
        code, err = self.run_main(TORCH_2_14_1, missing={"libnvshmem_host.so.3"})
        self.assertRefused(code, err, "not loadable")

    def test_refuses_range_pin(self):
        code, err = self.run_main(TORCH_2_14_1 + ["nvidia-cublas<=13.1.1.3,>=13.1.0.3" + LINUX])
        self.assertRefused(code, err, "expected an exact == pin")

    def test_refuses_unknown_nvidia_package(self):
        code, err = self.run_main(TORCH_2_14_1 + ["nvidia-cufile-cu13==1.15.0" + LINUX])
        self.assertRefused(code, err, "no mapping to system libraries")

    def test_refuses_unknown_cuda_toolkit_extra(self):
        code, err = self.run_main(["cuda-toolkit[cudart,newthing]==13.0.3" + LINUX])
        self.assertRefused(code, err, "no mapping for extras ['newthing']")

    def test_refuses_without_cuda_requirements(self):
        code, err = self.run_main(["filelock", "jinja2"])
        self.assertRefused(code, err, "no CUDA requirements")

    def test_refuses_when_not_installed(self):
        code, err = self.run_main(importlib.metadata.PackageNotFoundError("torch"))
        self.assertRefused(code, err, "is not installed")


if __name__ == "__main__":
    unittest.main()
