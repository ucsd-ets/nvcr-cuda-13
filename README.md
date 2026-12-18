# PARASOL NVIDIA DL image

`ghcr.io/ucsd-ets/parasol-nvidia-dl:<tag>` is a GPU image that leaves the CUDA
stack to NVIDIA and adds UC San Diego's usual tools on top.

| Layer | Source |
|---|---|
| CUDA 13.3.1 toolkit (nvcc), cuDNN 9.24, NCCL 2.30.7, TensorRT 11.1, Nsight, OpenMPI/UCX/rdma-core | NVIDIA's [CUDA Deep Learning](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/cuda-dl-base) base image, `nvcr.io/nvidia/cuda-dl-base:26.07-cuda13.3-devel-ubuntu24.04` ([release notes](https://docs.nvidia.com/deeplearning/frameworks/cuda-dl-release-notes/rel-26-07.html)) |
| OS packages: ssh, editors, tmux/screen, git, build tools, GDAL/PROJ, ... | Whatever [datahub-docker-stack](https://github.com/ucsd-ets/datahub-docker-stack)'s `datascience-notebook` and `scipy-ml-notebook` images `apt-get install`, read at build time |
| For research code: gdb, valgrind, meson and ninja, OpenBLAS/LAPACKE, FFTW, GSL, Eigen, SuiteSparse, TBB, Boost, HDF5/NetCDF tools, GMP/MPFR, GoogleTest/Catch2/benchmark, fmt/spdlog, protobuf, ripgrep, fd, GNU parallel, shellcheck, hyperfine, ..., and man pages | Ubuntu packages listed in [`apt/research.txt`](apt/research.txt); meson from PyPI, in the image's Python |
| `micromamba` (conda environments), `gh`, `rclone` | [conda-forge](https://conda-forge.org/), pinned in the Dockerfile ([below](#conda-environments-micromamba)) |
| `kubectl` | Kubernetes' release site ([dl.k8s.io](https://kubernetes.io/releases/download/)), latest stable at build time, in `/usr/local/bin` |
| Python 3.13, `jupyterhub-singleuser`, JupyterLab, Notebook, `uv` | uv-managed CPython under `/usr/local` (read-only to users), with the packages in its own site-packages like upstream's `/opt/conda`; Jupyter versions taken from upstream |
| PyTorch 2.14.1, torchvision 0.29.1, torchaudio 2.11.1 | Official PyPI wheels, running on the base image's cuDNN and NCCL instead of their own copies ([details](#how-pytorch-uses-nvidias-libraries)) |
| Data, NLP and deep learning libraries: pandas, pyarrow, scipy, scikit-learn, statsmodels, dask, numba, PyTables/h5py, scikit-image, matplotlib, seaborn, plotly, bokeh, altair, ipywidgets, Hugging Face transformers/datasets/accelerate, sentence-transformers, nltk, spaCy with `en_core_web_sm`, timm, OpenCV, TensorBoard, any-llm, ... | PyPI (spaCy's model from spaCy's GitHub releases), listed in [`python/requirements.txt`](python/requirements.txt): what upstream's `scipy-ml-notebook` has for these, without TensorFlow, plus spaCy, sentence-transformers and any-llm. pandas, statsmodels, bottleneck and numexpr at upstream's versions |
| `mkvenv` | Makes venvs that reuse the image's packages ([below](#python-packages-make-a-venv-with-mkvenv)) |

Like the upstream images, it runs as `jovyan` (UID 1000, group `users`) with
an `en_US.UTF-8` locale and ships upstream's Jupyter server settings and
`/run_jupyter.sh`. Unlike them, it has man pages, and it limits common thread
pools to the container's CPU limit ([below](#cpu-threads)). JupyterLab's
extension manager is read-only, since users can't install into the image's
Python anyway; JupyterLab 4.2.4's default PyPI manager also crashes at
startup with current httpx.

## How upstream changes get in

The [Dockerfile](Dockerfile) downloads upstream's `datascience-notebook` and
`scipy-ml-notebook` Dockerfiles from `UPSTREAM_REF` (default `main`), and
[`scripts/extract_upstream.py`](scripts/extract_upstream.py) pulls out:

- every package they `apt-get install`, plus [`apt/extra.txt`](apt/extra.txt)
  (what upstream gets from its own base image) and
  [`apt/research.txt`](apt/research.txt) (this image's additions), minus
  [`apt/exclude.txt`](apt/exclude.txt);
- upstream's `JUPYTERHUB_VERSION`, `JUPYTERSERVER_VERSION`,
  `JUPYTERLAB_VERSION` and `NOTEBOOK_VERSION`, and its `PANDAS_VERSION`,
  `STATSMODELS_VERSION`, `BOTTLENECK_VERSION` and `NUMEXPR_VERSION`.

So each build picks up upstream's current lists; nothing is synced by hand.
The build log shows what was read (`[upstream] ...` lines), and the image
keeps the results in `/usr/local/share/parasol/`.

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
- Upstream's Python package list itself.
  [`python/requirements.txt`](python/requirements.txt) is kept by hand,
  modeled on what upstream installs for data work, NLP and PyTorch, and says
  what it leaves out and why (TensorFlow first: it has no CUDA 13 build).
  Only the four versions above come from upstream.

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

That publishes `ghcr.io/ucsd-ets/parasol-nvidia-dl:20261217v1`, and also moves
`latest` to that image: every tag build does.

Every build re-reads upstream and re-resolves apt and Python packages, so
rebuilding the same commit later can produce a different image. To point a
tag such as `stable` at an image you already tested, retag it in the
registry instead of rebuilding:

```bash
docker buildx imagetools create -t ghcr.io/ucsd-ets/parasol-nvidia-dl:stable ghcr.io/ucsd-ets/parasol-nvidia-dl:20261217v1
```

To build locally (the NVIDIA base alone is a 6.1 GB download, 10.3 GB
unpacked):

```bash
docker build -t parasol-nvidia-dl .
```

## Using it on PARASOL

```bash
launch-scipy-ml.sh -i ghcr.io/ucsd-ets/parasol-nvidia-dl:20261217v1 -P Always
```

`-P Always` makes the node pull the current image for a tag; drop it once
you're done iterating. The image is large, so the first launch on a node
takes a while.

In a terminal, `python3`, `pip`, `jupyter` and `torchrun` are the image's,
and the default "Python 3 (ipykernel)" kernel is the same environment. It
already has PyTorch 2.14.1, torchvision 0.29.1 and torchaudio 2.11.1, and the
libraries in [`python/requirements.txt`](python/requirements.txt): pandas,
scikit-learn, matplotlib, Hugging Face transformers and the rest. Widgets,
`%matplotlib widget` and plotly figures render in JupyterLab.

spaCy comes with its small English pipeline, `en_core_web_sm`. Other spaCy
models need a venv: `python -m spacy download` installs a package, which the
image's read-only Python refuses. Models for sentence-transformers and
Hugging Face download into `~/.cache/huggingface`, in your home directory's
quota; larger ones take several GB.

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
  daemon, which PARASOL doesn't give you. The `nvtx` package it needs is
  preinstalled.

Both Nsight tools work on PARASOL, Nsight Compute included: the cluster lets
users read GPU performance counters, which `ncu` needs. On a cluster that
reserves them for admins, `ncu` stops with `ERR_NVGPUCTRPERM`; Nsight Systems
timelines work either way.

What the dashboards and `nvitop` can't show, on any Kubernetes cluster:

- **MIG slices:** NVIDIA's driver doesn't report utilization for one MIG
  instance, so utilization charts stay empty or read N/A. Memory still works.
- **Shared or time-sliced GPUs:** the numbers are for the whole card,
  including other users' work.
- **Process lists:** the container can't see GPU processes, so `nvitop`'s
  process panel is mostly empty. Per-device numbers are fine.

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
uv pip install polars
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
kernels, `source ~/venvs/myproject/bin/activate` and uv (`uv pip`, `uv add`,
`uv sync`, `uv run`) notice and rerun mkvenv by themselves. Anything else
started from the venv (its `python`, or a command installed in it) stops with
a message saying to run `mkvenv ~/venvs/myproject`. `MKVENV_NO_CHECK=1` skips
the check. Each of these messages names the image the venv was set up on and
the image now running, e.g.

```
mkvenv:   venv set up on:  ghcr.io/ucsd-ets/parasol-nvidia-dl:20261201v1 (git 1a2b3c4d5e6f, built 2026-12-01T18:04Z)
mkvenv:   image running:   ghcr.io/ucsd-ets/parasol-nvidia-dl:20261217v1 (git 69642e3abcde, built 2026-12-17T21:30Z)
```

The running image's name is in `/usr/local/share/parasol/image` (CI writes the
tag and commit it built; a local build says `local build`). The venv keeps
its copy in `~/venvs/myproject/.mkvenv-image`: `first=` is the image mkvenv
first set it up on, `last=` the one its stubs come from. Venvs made before
mkvenv recorded this show `unknown` until mkvenv next runs on them.

Things to know:

- **Compiled packages depend on each other.** Changing one the image has can
  break the image's packages built against it. For example, installing
  another torch keeps the image's torchvision, which was built for
  torch 2.14.1, because torchvision only asks for `torch>=2.14.0`. Change
  torch, torchvision and torchaudio together.
- **Widgets and interactive plots** (ipywidgets, ipympl, plotly) draw through
  JupyterLab extensions, which come from the image, not from the venv. Keep
  those packages at the image's versions in a venv; another version may
  install fine and then not display.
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

Packages in `~/.local` (from `pip install --user`, or from an older image) are
ignored: the image sets `PYTHONNOUSERSITE=1`, in its environment and in
`/etc/bash.bashrc` for ssh sessions, so they can't shadow the image's
packages in the image's Python, mkvenv venvs or micromamba environments. If
an import that used to work now fails with `ModuleNotFoundError`, install
that package into a venv instead, and delete `~/.local/lib/python3.*` once
nothing needs it.

### Conda environments: micromamba

For a project that ships an `environment.yml`, or needs packages that only
conda has, use `micromamba`. It reads the same files and takes the same
commands as `conda` for creating and using environments, and needs no root.
`conda` and `mamba` themselves aren't installed.

```bash
micromamba env create -f environment.yml
```

```bash
micromamba activate myenv
```

To use it from Jupyter, the environment needs `ipykernel`:

```bash
python -m ipykernel install --user --name myenv --display-name "Python (myenv)"
```

`micromamba activate` works in any terminal without `micromamba shell init`.

- **Where things go:** environments in `~/micromamba/envs`, downloaded
  packages in `~/micromamba/pkgs`, both in your home directory's quota. Even
  Python with NumPy alone takes about 450 MB, cache included.
  `micromamba clean --all` empties the package cache; `micromamba env remove
  -n myenv` deletes an environment.
- **Channels:** conda-forge only. An `environment.yml` that lists `defaults`
  gets conda-forge instead, because Anaconda's own channels need a paid
  license at UC San Diego's size. Naming one of them by URL still works, and
  micromamba warns about it; check the license first.
- **Separate from the image:** a conda environment has its own Python and
  its own libraries. PyTorch or TensorFlow installed there bring their own
  CUDA libraries (several GB), as they do in a `uv venv`.

### CPU threads

A container sees all of its node's cores, so OpenMP, OpenBLAS, MKL and
PyTorch would each start one thread per core of the node, far more than the
container may use, which slows everything down. The image sets
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to the
container's CPU limit, rounded up. It reads the limit from the container's
cgroup, where Kubernetes puts the pod's CPU limit (and `docker run --cpus`
its own), so it works on any cluster; without a limit they stay unset.
Jupyter kernels, terminals, ssh sessions and bash scripts all get them. Set
any of them yourself to override it
([`scripts/cpu-threads.sh`](scripts/cpu-threads.sh)).

## Requirements and caveats

- **GPUs:** Turing (compute capability 7.5) or newer. CUDA 13 dropped Pascal
  (GTX 10xx) and Volta.
- **Host driver:** CUDA 13.3's own driver branch is R610. R580 or newer works
  through CUDA's minor-version compatibility, with limits such as no JIT
  compilation of newer PTX. On data-center GPUs, NVIDIA's entrypoint
  automatically enables the bundled forward-compatibility libraries when the
  host driver is older. NVIDIA's startup banner warns when the driver is too
  old.
- **Size:** about an 8.2 GB download (compressed layers) and 16.4 GB
  unpacked. Of the unpacked size, the NVIDIA base is 10.3 GB, PyTorch
  2.4 GB, the data, NLP and deep learning libraries 1.7 GB, the OS packages
  1.3 GB (the research packages about 0.5 GB of that), Jupyter 0.3 GB and
  micromamba with gh and rclone 0.17 GB. Docker's default image store keeps
  the compressed layers too, so locally the image takes about 24 GB of disk.
- **Tested on PARASOL GPUs:** eight RTX PRO 6000 Blackwells, and four A30s
  as two NVLink pairs. CI builds without a GPU, so GPU behavior is checked
  on the cluster. After bumping `BASE_IMAGE` or PyTorch, rerun the
  [multi-GPU check](#testing-on-gpus) on a PARASOL node before tagging the
  image for users.
- **SSH host keys:** `openssh-server` generates host keys at build time, so
  every container from one image shares them (same as the upstream images).
- **ccache:** meson builds go through ccache by themselves, which keeps
  compiled objects in `~/.cache/ccache`, up to 1 GB per user here (ccache's
  own default is 5 GB). `ccache -C` empties it; `ccache -M 2G` sets your own
  limit.
- **Man pages** of the base image's own Ubuntu packages come from Ubuntu's
  current update where the base has an older version (man pages rarely
  differ between them). Packages NVIDIA built itself, such as its rdma-core,
  have none.

## Maintenance

- **NVIDIA base:** `BASE_IMAGE` in the Dockerfile. NVIDIA publishes
  `cuda-dl-base` monthly as `YY.MM-cudaX.Y-devel-ubuntu24.04`. Newer releases
  also carry Ubuntu security updates.
- **uv:** `UV_VERSION`. The build uses uv's preview `python install --default`;
  recheck it when bumping. mkvenv's image check under uv depends on how uv
  caches what it knows about a venv's Python; the build's smoke test fails if
  a new uv changes that, and the Dockerfile's comment there says what to do.
- **Research packages:** [`apt/research.txt`](apt/research.txt). They go
  through the same check as upstream's: the build fails if one would change
  a package NVIDIA installed. meson is `MESON_VERSION`, from PyPI.
- **Python libraries:** [`python/requirements.txt`](python/requirements.txt).
  Each build takes their newest versions, except upstream's four pins and
  `IPYWIDGETS_VERSION`, `JUPYTERLAB_WIDGETS_VERSION`, `IPYMPL_VERSION` and
  `PLOTLY_VERSION` in the Dockerfile, which carry JupyterLab extensions: bump
  those only to versions whose extension supports upstream's JupyterLab (the
  smoke test fails otherwise). spaCy stays on the minor version of its
  English model; the comment in the list says how to move both. If the build
  stops because a library needs another torch, Jupyter or GPU-tool version
  than the image's, that library has outgrown the image's pins: hold it back
  with a pin in the list, or move the pins.
- **micromamba, gh, rclone:** `MICROMAMBA_PKG` and `MICROMAMBA_SHA256` (the
  file name and sha256 of conda-forge's `linux-64` micromamba package; both
  are in conda-forge's
  [repodata](https://conda.anaconda.org/conda-forge/linux-64/repodata.json)),
  `TOOLS_GH_VERSION` and `TOOLS_RCLONE_VERSION` (conda-forge versions).
- **kubectl:** `TOOLS_KUBECTL_VERSION`. The default, `stable`, takes the
  latest stable release at each build (checked against Kubernetes' sha256);
  set a tag such as `v1.35.0` to pin it, e.g. to stay within one minor
  version of the cluster.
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
launch-scipy-ml.sh -i ghcr.io/ucsd-ets/parasol-nvidia-dl:<tag> -g 2 -c 8 -m 32
```

Then, in the pod:

```bash
git clone https://github.com/ucsd-ets/parasol-nvidia-dl
```

```bash
bash parasol-nvidia-dl/tests/nccl/run.sh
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
`/usr/local/share/parasol/wheels`, where a plain venv can opt in with
`uv pip install --find-links /usr/local/share/parasol/wheels torch==2.14.1 ...`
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
