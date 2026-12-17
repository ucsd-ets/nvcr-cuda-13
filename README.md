# CUDA 13 image for DataHub/DSMLP

`ghcr.io/ucsd-ets/nvcr-cuda-13:<tag>` is a GPU image that leaves the CUDA
stack to NVIDIA and adds UC San Diego's usual tools on top.

| Layer | Source |
|---|---|
| CUDA 13.3.1 toolkit (nvcc), cuDNN 9.24, NCCL 2.30.7, TensorRT 11.1, Nsight, OpenMPI/UCX/rdma-core | NVIDIA's [CUDA Deep Learning](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/cuda-dl-base) base image, `nvcr.io/nvidia/cuda-dl-base:26.07-cuda13.3-devel-ubuntu24.04` ([release notes](https://docs.nvidia.com/deeplearning/frameworks/cuda-dl-release-notes/rel-26-07.html)) |
| OS packages: ssh, editors, tmux/screen, git, build tools, GDAL/PROJ, ... | Whatever [datahub-docker-stack](https://github.com/ucsd-ets/datahub-docker-stack)'s `datascience-notebook` and `scipy-ml-notebook` images `apt-get install`, read at build time |
| Python 3.13, `jupyterhub-singleuser`, JupyterLab, Notebook, `uv` | uv-managed CPython under `/usr/local` (read-only to users); Jupyter versions taken from upstream |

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

### Python packages: use your own venv

The image's Python and Jupyter environment is read-only. Create a venv in
your home directory with `uv` and register it as a Jupyter kernel:

```bash
uv venv ~/venvs/myproject
```

```bash
source ~/venvs/myproject/bin/activate
```

```bash
uv pip install ipykernel numpy pandas
```

```bash
python -m ipykernel install --user --name myproject --display-name "Python (myproject)"
```

Pick "Python (myproject)" from the JupyterLab launcher or the kernel menu.
`uv pip install` outside a venv stops with "No virtual environment found",
which is expected.

PyTorch, TensorFlow and other frameworks installed with pip bring their own
CUDA, cuDNN and NCCL as `nvidia-*` wheels (several GB per venv) and don't use
the image's copies. The image's NVIDIA libraries are what `nvcc`, CUDA
extensions and anything else compiled in the container link against.

## Requirements and caveats

- **GPUs:** Turing (compute capability 7.5) or newer. CUDA 13 dropped Pascal
  (GTX 10xx) and Volta.
- **Host driver:** CUDA 13.3's own driver branch is R610. R580 or newer works
  through CUDA's minor-version compatibility, with limits such as no JIT
  compilation of newer PTX. On data-center GPUs, NVIDIA's entrypoint
  automatically enables the bundled forward-compatibility libraries when the
  host driver is older. NVIDIA's startup banner warns when the driver is too
  old.
- **Size:** about 18 GB unpacked.
- **SSH host keys:** `openssh-server` generates host keys at build time, so
  every container from one image shares them (same as the upstream images).

## Maintenance

- **NVIDIA base:** `BASE_IMAGE` in the Dockerfile. NVIDIA publishes
  `cuda-dl-base` monthly as `YY.MM-cudaX.Y-devel-ubuntu24.04`. Newer releases
  also carry Ubuntu security updates.
- **uv:** `UV_VERSION`. The build uses uv's preview `python install --default`;
  recheck it when bumping.
- **Python:** `PYTHON_VERSION`; see above before changing the minor version.
- **Tests** for the upstream reader:

  ```bash
  python3 -m unittest discover -s scripts
  ```

See [additional-information.md](additional-information.md) for general
Dockerfile tips.
