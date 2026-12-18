# CUDA 13 image for DataHub/DSMLP

`ghcr.io/ucsd-ets/nvcr-cuda-13:<tag>` is a GPU image that leaves the CUDA
stack to NVIDIA and adds UC San Diego's usual tools on top.

| Layer | Source |
|---|---|
| CUDA 13.3.1 toolkit (nvcc), cuDNN 9.24, NCCL 2.30.7, TensorRT 11.1, Nsight, OpenMPI/UCX/rdma-core | NVIDIA's [CUDA Deep Learning](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/cuda-dl-base) base image, `nvcr.io/nvidia/cuda-dl-base:26.07-cuda13.3-devel-ubuntu24.04` ([release notes](https://docs.nvidia.com/deeplearning/frameworks/cuda-dl-release-notes/rel-26-07.html)) |
| OS packages: ssh, editors, tmux/screen, git, build tools, GDAL/PROJ, ... | Whatever [datahub-docker-stack](https://github.com/ucsd-ets/datahub-docker-stack)'s `datascience-notebook` and `scipy-ml-notebook` images `apt-get install`, read at build time |
| Python 3.13, `jupyterhub-singleuser`, JupyterLab, Notebook, `uv` | uv-managed CPython under `/usr/local` (read-only to users), with the packages in its own site-packages like upstream's `/opt/conda`; Jupyter versions taken from upstream |
| PyTorch 2.14.1, torchvision 0.29.1, torchaudio 2.11.1 | Official PyPI wheels, running on the base image's cuDNN and NCCL instead of their own copies ([details](#how-pytorch-uses-nvidias-libraries)) |
| `mkvenv` | Makes venvs that reuse the image's packages ([below](#python-packages-make-a-venv-with-mkvenv)) |

Like the upstream images, it runs as `jovyan` (UID 1000, group `users`) with
an `en_US.UTF-8` locale and ships upstream's Jupyter server settings and
`/run_jupyter.sh`.

## How upstream changes get in

The [Dockerfile](Dockerfile) downloads upstream's `datascience-notebook` and
`scipy-ml-notebook` Dockerfiles from `UPSTREAM_REF` (default `main`), and
[`scripts/extract_upstream.py`](scripts/extract_upstream.py) pulls out:

- every package they `apt-get install`, plus [`apt/extra.txt`](apt/extra.txt),
  minus [`apt/exclude.txt`](apt/exclude.txt);
- upstream's `JUPYTERHUB_VERSION`, `JUPYTERSERVER_VERSION`,
  `JUPYTERLAB_VERSION` and `NOTEBOOK_VERSION`.

So each build picks up upstream's current lists; nothing is synced by hand.
The build log shows what was read (`[upstream] ...` lines), and the image
keeps the results in `/usr/local/share/datahub/`.

Guard rails:

- If upstream's Dockerfiles change shape so the script can't read them with
  certainty (for example packages moved into a file, or `$VARS` in package
  names), the build **fails** rather than silently dropping packages. Update
  the script, or freeze upstream with `--build-arg UPSTREAM_REF=<commit>`.
- If installing those packages would change or remove anything NVIDIA put in
  the base image, the build fails and shows the diff. Put the package that
  caused it in `apt/exclude.txt`.

Not followed automatically:

- **Python version** (`PYTHON_VERSION` in the Dockerfile). Users' venvs point
  at this interpreter, so it changes only on purpose. Patch updates
  (3.13.13 → 3.13.14) keep existing venvs working. A minor update
  (3.13 → 3.14) breaks them. The build log warns when upstream's version
  differs.
- The few OS tweaks upstream makes outside `apt-get` (screen permissions,
  `libncurses.so.5` links), which are mirrored by hand in the Dockerfile. The
  build log lists upstream's non-apt commands so changes there are visible.
- Upstream `scipy-ml-notebook`'s framework pins (PyTorch, TensorFlow), which
  target CUDA 12. This image's PyTorch version is set by the NVIDIA base; see
  below.

## Releasing

GitHub Actions ([`.github/workflows/docker.yml`](.github/workflows/docker.yml))
builds and pushes to ghcr.io only when a tag is pushed. The tag decides which
commit gets built, so tag the commit you mean (normally `main` after merging):

```bash
git tag 20261217v1
```

```bash
git push origin 20261217v1
```

That publishes `ghcr.io/ucsd-ets/nvcr-cuda-13:20261217v1`, and also moves
`latest` to that image: every tag build does.

Every build re-reads upstream and re-resolves apt and Python packages, so
rebuilding the same commit later can produce a different image. To point a
tag such as `stable` at an image you already tested, retag it in the
registry instead of rebuilding:

```bash
docker buildx imagetools create -t ghcr.io/ucsd-ets/nvcr-cuda-13:stable ghcr.io/ucsd-ets/nvcr-cuda-13:20261217v1
```

To build locally (the NVIDIA base alone is 16.5 GB unpacked):

```bash
docker build -t nvcr-cuda-13 .
```

## Using it on DSMLP

```bash
launch-scipy-ml.sh -i ghcr.io/ucsd-ets/nvcr-cuda-13:20261217v1 -P Always
```

`-P Always` makes the node pull the current image for a tag; drop it once
you're done iterating. The image is large, so the first launch on a node
takes a while.

In a terminal, `python3`, `pip`, `jupyter` and `torchrun` are the image's,
and the default "Python 3 (ipykernel)" kernel is the same environment. It
already has PyTorch 2.14.1, torchvision 0.29.1 and torchaudio 2.11.1.

### Watching and profiling the GPU

Three tools come preinstalled. They're part of the image's Jupyter
environment, since JupyterLab extensions can't be added from a venv:

- **GPU dashboards**
  ([jupyterlab-nvdashboard](https://github.com/rapidsai/jupyterlab-nvdashboard)):
  the GPU icon in JupyterLab's left sidebar opens live charts of GPU
  utilization, GPU memory, PCIe and NVLink throughput, and CPU/RAM. Drag them
  next to your notebook.
- **`nvitop`** in a terminal: an interactive `nvidia-smi`. In Python,
  `nvitop.ResourceMetricCollector` records GPU metrics around a training
  loop.
- **Nsight**
  ([jupyterlab-nvidia-nsight](https://pypi.org/project/jupyterlab-nvidia-nsight/)):
  profile notebook cells with the image's Nsight Systems (`nsys`) or Nsight
  Compute (`ncu`). In a notebook, choose **NVIDIA Nsight > Profiling with
  Nsight Systems...** (or Compute), which restarts the kernel under the
  profiler. Select cells and use the new "Run and profile" toolbar button
  (Ctrl/Cmd+Shift+Enter) to run them under it. The report (`.nsys-rep` or
  `.ncu-rep`) is saved next to the notebook; download it and open it in the
  Nsight desktop app. The menu's "Nsight Streamer" item needs a Docker
  daemon, which DSMLP doesn't give you. The `nvtx` package it needs is
  preinstalled.

What they can't show, on any Kubernetes cluster:

- **MIG slices:** NVIDIA's driver doesn't report utilization for one MIG
  instance, so utilization charts stay empty or read N/A. Memory still works.
- **Shared or time-sliced GPUs:** the numbers are for the whole card,
  including other users' work.
- **Process lists:** the container can't see GPU processes, so `nvitop`'s
  process panel is mostly empty. Per-device numbers are fine.
- **Nsight Compute** (`ncu`) needs access to GPU performance counters, which
  clusters usually reserve for admins (`ERR_NVGPUCTRPERM`). Nsight Systems
  timelines work without it.

### Python packages: make a venv with mkvenv

The image's Python is read-only: `pip install` there stops with
"externally-managed-environment". Make a venv in your home directory with
`mkvenv` instead. It starts with every package the image has, PyTorch
included, without copying them (it takes a few MB), and you install anything
else on top:

```bash
mkvenv ~/venvs/myproject
```

```bash
source ~/venvs/myproject/bin/activate
```

```bash
uv pip install pandas
```

```bash
python -m ipykernel install --user --name myproject --display-name "Python (myproject)"
```

Pick "Python (myproject)" from the JupyterLab launcher or the kernel menu.
`pip install` works in the venv too.

mkvenv creates the venv with `--system-site-packages` and adds a
metadata-only stub of each image package, so uv and pip treat the image's
packages as installed at the image's versions. Installing something the image
already satisfies downloads nothing. Asking for a different version installs a
real copy into the venv, which then wins over the image's.

**After an image update** the stubs no longer match the image. Jupyter
kernels and `source ~/venvs/myproject/bin/activate` notice and rerun mkvenv by
themselves. Anything else started from the venv (`python`, `uv`) stops with a
message saying to run `mkvenv ~/venvs/myproject`. `MKVENV_NO_CHECK=1` skips
the check.

Things to know:

- **Compiled packages depend on each other.** Changing one the image has can
  break the image's packages built against it. For example, installing
  another torch keeps the image's torchvision, which was built for
  torch 2.14.1, because torchvision only asks for `torch>=2.14.0`. Change
  torch, torchvision and torchaudio together.
- **uv projects:** `uv sync` deletes the stubs of packages the project
  doesn't list. Use `uv sync --inexact`, or rerun mkvenv afterwards
  (`uv run` keeps them).
- **`uv pip freeze`** lists every image package, including the `+system`
  placeholders below, so its output isn't a requirements file for other
  machines. List your own requirements instead.
- **With the venv activated**, its `jupyter` runs under the venv and can't
  find JupyterLab's files. Use the image's JupyterLab and pick the venv's
  kernel.

For a venv that shares nothing with the image, use `uv venv ~/venvs/NAME`
instead. Every package in it is its own copy; uv hardlinks them from its cache
(`~/.cache/uv`), so a second venv with the same packages takes almost no
extra space. PyTorch installed there brings its own CUDA, cuDNN and NCCL as
`nvidia-*` wheels (about 5.4 GB with its cache), as TensorFlow and JAX do.

Venvs of either kind survive restarts and image updates as long as the image
stays on Python 3.13.

## Requirements and caveats

- **GPUs:** Turing (compute capability 7.5) or newer. CUDA 13 dropped Pascal
  (GTX 10xx) and Volta.
- **Host driver:** CUDA 13.3's own driver branch is R610. R580 or newer works
  through CUDA's minor-version compatibility, with limits such as no JIT
  compilation of newer PTX. On data-center GPUs, NVIDIA's entrypoint
  automatically enables the bundled forward-compatibility libraries when the
  host driver is older. NVIDIA's startup banner warns when the driver is too
  old.
- **Size:** about 21.6 GB unpacked, of which PyTorch is about 3.4 GB.
- **PyTorch on GPUs** hasn't been tested yet; the build environment has no
  GPU. Before relying on it, run the [multi-GPU check](#testing-on-gpus) on
  a DSMLP node.
- **SSH host keys:** `openssh-server` generates host keys at build time, so
  every container from one image shares them (same as the upstream images).

## Maintenance

- **NVIDIA base:** `BASE_IMAGE` in the Dockerfile. NVIDIA publishes
  `cuda-dl-base` monthly as `YY.MM-cudaX.Y-devel-ubuntu24.04`. Newer releases
  also carry Ubuntu security updates.
- **uv:** `UV_VERSION`. The build uses uv's preview `python install --default`;
  recheck it when bumping.
- **Python:** `PYTHON_VERSION`; see above before changing the minor version.
- **PyTorch:** `TORCH_VERSION`, `TORCHVISION_VERSION`, `TORCHAUDIO_VERSION`.
  They move together with `BASE_IMAGE`; see below.
- **mkvenv:** [`scripts/mkvenv`](scripts/mkvenv). The Dockerfile pins its
  shebang to the image's interpreter, and the build's smoke test makes a venv
  with it as `jovyan`.
- **Tests** for the scripts:

  ```bash
  python3 -m unittest discover -s scripts
  ```

### Testing on GPUs

[`tests/nccl/run.sh`](tests/nccl/run.sh) checks NCCL across every GPU in a
pod. Launch one with two or more Turing-or-newer GPUs:

```bash
launch-scipy-ml.sh -i ghcr.io/ucsd-ets/nvcr-cuda-13:<tag> -g 2 -c 8 -m 32
```

Then, in the pod:

```bash
git clone https://github.com/ucsd-ets/nvcr-cuda-13
```

```bash
bash nvcr-cuda-13/tests/nccl/run.sh
```

It reports the GPUs, driver and topology, and stops early if the pod has fewer
than two GPUs or GPUs older than Turing. Under `torchrun`, one process per
GPU runs every NCCL collective PyTorch uses and checks each result, confirms
PyTorch loaded the image's `libnccl`, and measures all_reduce and all_gather
bandwidth. Then it builds NVIDIA's
[nccl-tests](https://github.com/NVIDIA/nccl-tests) against the image's NCCL
and runs `all_reduce_perf` and `all_gather_perf` as the baseline. At large
sizes PyTorch's bus bandwidth should be close to nccl-tests'. It ends with
PASS or FAIL and keeps everything, including NCCL's debug log, in
`./nccl-check-<time>/`. `DRY_RUN=1` runs it without GPUs, to test the script
itself.

### How PyTorch uses NVIDIA's libraries

PyTorch's pip wheels depend on `nvidia-*` and `cuda-toolkit` packages that
carry their own copies of CUDA, cuDNN and NCCL (about 3.3 GB). torch 2.14.x
pins exactly the cuDNN (9.24.0.43) and NCCL (2.30.7) in this base image, so
the build installs torch without those packages and runs
[`scripts/make_system_stubs.py`](scripts/make_system_stubs.py). It writes one
metadata-only placeholder wheel per pinned package, e.g.
`nvidia-nccl-cu13==2.30.7+system`. That satisfies pip and uv
(`uv pip check` passes), and torch finds the base image's libraries through
the normal library search. Before writing anything, the script checks that
each library loads and that cuDNN, NCCL, the CUDA runtime and cuBLAS are at
least the versions torch pins.

The placeholders are installed in the image's Python like any other package,
so mkvenv venvs get them too. The wheels stay in
`/usr/local/share/datahub/wheels`, where a plain venv can opt in with
`uv pip install --find-links /usr/local/share/datahub/wheels torch==2.14.1 ...`
(about 2.2 GB instead of 5.4 GB). Their `+system` versions sort above PyPI's,
so uv picks them whenever the requested torch pins the same versions. Freezes
and lockfiles made that way name versions that exist only in this image. The
image doesn't offer them by default (no `UV_FIND_LINKS`): with uv 0.13,
offering them to `uv lock` makes `uv add torch==2.14.1` fail to resolve.

When bumping `BASE_IMAGE`, pick the torch release whose `nvidia-cudnn-cu13`
and `nvidia-nccl-cu13` pins match the new base. The pins are listed on PyPI,
for example `https://pypi.org/pypi/torch/2.14.1/json` under `requires_dist`.
If torch pins newer libraries than the base has, the build stops with the
mismatch. torchaudio has had no release since 2.11.1, which accepts any
torch from 2.11 on.

See [additional-information.md](additional-information.md) for general
Dockerfile tips.
