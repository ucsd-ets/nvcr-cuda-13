# CUDA image for UC San Diego DataHub/DSMLP.
#
#   * Base: NVIDIA's CUDA Deep Learning image. NVIDIA installs (and licenses)
#     the CUDA toolkit with nvcc, cuDNN, NCCL, TensorRT and the multi-node
#     networking stack. Nothing below installs or upgrades any of those.
#   * OS packages: the ones ucsd-ets/datahub-docker-stack's
#     datascience-notebook and scipy-ml-notebook images apt-get install, read
#     from their Dockerfiles at build time, plus apt/extra.txt, minus
#     apt/exclude.txt. Upstream changes arrive with the next build.
#   * Python: a uv-managed CPython under /usr/local, read-only to users, runs
#     jupyterhub-singleuser at upstream's Jupyter versions. Users create their
#     own environments with `uv venv`.
#   * PyTorch (default kernel): official pip wheels running on the base's
#     NVIDIA libraries instead of their own copies, via placeholder packages.

ARG BASE_IMAGE=nvcr.io/nvidia/cuda-dl-base:26.07-cuda13.3-devel-ubuntu24.04
ARG UV_VERSION=0.13.17

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM ${BASE_IMAGE}

LABEL maintainer="UC San Diego ITS/ETS <ets-consult@ucsd.edu>"

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG DEBIAN_FRONTEND=noninteractive

# Branch, tag or commit of ucsd-ets/datahub-docker-stack to follow.
ARG UPSTREAM_REF=main
ARG UPSTREAM_URL=https://raw.githubusercontent.com/ucsd-ets/datahub-docker-stack/${UPSTREAM_REF}/images

# Python is pinned here rather than taken from upstream: users' venvs point at
# this interpreter, so a new minor version breaks them (patch updates don't).
# The build log warns when upstream's version differs.
ARG PYTHON_VERSION=3.13.13

# --- uv and a uv-managed CPython ---------------------------------------------
# --default links python, python3 and python3.13 into /usr/local/bin through
# uv's minor-version directory, which is what lets user venvs survive patch
# updates. It also lets `uv venv` find this Python instead of downloading one.
# (--default is a uv preview feature; recheck it when bumping UV_VERSION.)
COPY --from=uv /uv /uvx /usr/local/bin/
RUN UV_PYTHON_INSTALL_DIR=/usr/local/share/uv/python \
    UV_PYTHON_BIN_DIR=/usr/local/bin \
    uv python install --default --preview-features python-install-default \
        "${PYTHON_VERSION}"

# --- OS packages from upstream -----------------------------------------------
ADD ${UPSTREAM_URL}/datascience-notebook/Dockerfile /tmp/upstream/datascience-notebook.Dockerfile
ADD ${UPSTREAM_URL}/scipy-ml-notebook/Dockerfile /tmp/upstream/scipy-ml-notebook.Dockerfile
COPY scripts/extract_upstream.py /tmp/build/
COPY apt/ /tmp/build/apt/

# The final package list and upstream's Jupyter versions are kept in
# /usr/local/share/datahub/ for reference. The build fails if apt would change
# or remove any package NVIDIA (or its networking vendors) installed.
RUN mkdir -p /usr/local/share/datahub && \
    python3 -I /tmp/build/extract_upstream.py \
        --dockerfile /tmp/upstream/datascience-notebook.Dockerfile \
        --dockerfile /tmp/upstream/scipy-ml-notebook.Dockerfile \
        --extra /tmp/build/apt/extra.txt \
        --exclude /tmp/build/apt/exclude.txt \
        --apt-out /usr/local/share/datahub/apt-packages.txt \
        --arg JUPYTERHUB_VERSION --arg JUPYTERSERVER_VERSION \
        --arg JUPYTERLAB_VERSION --arg NOTEBOOK_VERSION \
        --args-out /usr/local/share/datahub/upstream-versions.env \
        --check-arg "PYTHON_VERSION=python-${PYTHON_VERSION}" && \
    echo "UPSTREAM_REF=${UPSTREAM_REF}" >> /usr/local/share/datahub/upstream-versions.env && \
    dpkg-query -W -f '${Package}=${Version}\t${Maintainer}\n' | \
        awk -F'\t' 'tolower($2) !~ /ubuntu/ {print $1}' | sort > /tmp/vendor-packages && \
    apt-get update && \
    xargs -a /usr/local/share/datahub/apt-packages.txt \
        apt-get install -y --no-install-recommends && \
    if [[ -s /tmp/vendor-packages ]]; then \
        dpkg-query -W -f '${Package}=${Version}\n' $(cut -d= -f1 /tmp/vendor-packages) | sort | \
            diff -u /tmp/vendor-packages - || \
            { echo "apt changed NVIDIA-installed packages (diff above); add the package that pulled them in to apt/exclude.txt" >&2; exit 1; }; \
    fi && \
    apt-get clean && rm -rf /var/lib/apt/lists/* /tmp/vendor-packages

# --- OS tweaks upstream makes outside apt-get (mirrored by hand) -------------
#   datascience-notebook: let non-root users run screen
#   scipy-ml-notebook: libncurses.so.5 / libtinfo.so.5 compat links (Stata 17)
#   jupyter/docker-stacks: en_US.UTF-8 locale
RUN if dpkg -s screen >/dev/null 2>&1; then \
        chmod g-s /usr/bin/screen && chmod 1777 /var/run/screen; \
    fi && \
    libdir="/usr/lib/$(uname -m)-linux-gnu" && \
    for lib in libncurses libtinfo; do \
        test -e "${libdir}/${lib}.so.6" || { echo "missing ${libdir}/${lib}.so.6" >&2; exit 1; }; \
        test -e "${libdir}/${lib}.so.5" || ln -s "${lib}.so.6" "${libdir}/${lib}.so.5"; \
    done && \
    echo "en_US.UTF-8 UTF-8" > /etc/locale.gen && \
    locale-gen
ENV LANG=en_US.UTF-8 \
    LANGUAGE=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8

# --- jovyan (UID 1000, group users), as in the upstream images ---------------
# The base image has Ubuntu's default "ubuntu" user on UID 1000; remove it the
# way jupyter/docker-stacks does.
ARG NB_USER=jovyan
ARG NB_UID=1000
ARG NB_GID=100
RUN existing="$(getent passwd "${NB_UID}" | cut -d: -f1 || true)" && \
    if [[ -n "${existing}" ]]; then userdel --remove "${existing}"; fi && \
    useradd --no-log-init --create-home --shell /bin/bash \
        --uid "${NB_UID}" --gid "${NB_GID}" "${NB_USER}"
ENV NB_USER=${NB_USER} \
    NB_UID=${NB_UID} \
    NB_GID=${NB_GID}

# --- Jupyter -----------------------------------------------------------------
# jupyterhub-singleuser and friends at upstream's versions, in a venv under
# /usr/local that users can read but not change. It also provides the default
# "Python 3 (ipykernel)" kernel; users register their own venvs as kernels.
# Bytecode is precompiled because users can't write .pyc files here.
# Only its jupyter*/ipython* commands go on PATH: `python` stays the bare
# interpreter, so `uv pip install` outside a venv tells users to run
# `uv venv` instead of failing on this venv's permissions.
RUN set -a && . /usr/local/share/datahub/upstream-versions.env && set +a && \
    uv venv --no-cache --python /usr/local/bin/python3 /usr/local/venv && \
    uv pip install --no-cache --compile-bytecode --python /usr/local/venv/bin/python \
        "jupyterhub==${JUPYTERHUB_VERSION}" \
        "jupyter_server==${JUPYTERSERVER_VERSION}" \
        "jupyterlab==${JUPYTERLAB_VERSION}" \
        "notebook==${NOTEBOOK_VERSION}" \
        ipykernel && \
    ln -s /usr/local/venv/bin/jupyter* /usr/local/venv/bin/ipython* /usr/local/bin/ && \
    jupyter labextension disable @jupyterlab/extensionmanager-extension && \
    mkdir -p /etc/jupyter

# --- PyTorch on NVIDIA's libraries -------------------------------------------
# PyTorch's pip wheels normally bring their own CUDA, cuDNN and NCCL (~3.3 GB)
# and ignore the base image's. TORCH_VERSION is the release whose pins match
# this base exactly (torch 2.14.x: cuDNN 9.24.0.43, NCCL 2.30.7), so
# scripts/make_system_stubs.py can satisfy those pins with metadata-only
# placeholder wheels, and torch loads NVIDIA's libraries instead. It refuses,
# failing the build, if the base's libraries are older than torch's pins, e.g.
# after bumping TORCH_VERSION without BASE_IMAGE. The placeholders stay in
# /usr/local/share/datahub/wheels, and UV_FIND_LINKS offers them to users'
# venvs. (torchaudio has no release after 2.11; 2.11.1 accepts torch>=2.11.)
ARG TORCH_VERSION=2.14.1
ARG TORCHVISION_VERSION=0.29.1
ARG TORCHAUDIO_VERSION=2.11.1
COPY scripts/make_system_stubs.py /tmp/build/
RUN wheels=/usr/local/share/datahub/wheels && \
    uv pip install --no-cache --compile-bytecode --python /usr/local/venv/bin/python --no-deps \
        "torch==${TORCH_VERSION}" && \
    /usr/local/venv/bin/python -I /tmp/build/make_system_stubs.py --out "${wheels}" && \
    uv pip install --no-cache --compile-bytecode --python /usr/local/venv/bin/python \
        --find-links "${wheels}" \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
        "torchaudio==${TORCHAUDIO_VERSION}" \
        numpy && \
    uv pip check --python /usr/local/venv/bin/python
ENV UV_FIND_LINKS=/usr/local/share/datahub/wheels

# Upstream's Jupyter server settings, and the launcher the upstream GPU image
# ships at /run_jupyter.sh. (/etc/jupyter must exist beforehand: if ADD
# --chmod creates it, the directory gets mode 644 and users can't enter it.)
ADD --chmod=644 ${UPSTREAM_URL}/datascience-notebook/scripts/jupyter_server_config.py /etc/jupyter/jupyter_server_config.py
ADD --chmod=755 ${UPSTREAM_URL}/scipy-ml-notebook/run_jupyter.sh /run_jupyter.sh
COPY --chmod=755 scripts/start-notebook.sh /usr/local/bin/start-notebook.sh

# Smoke test, then drop root.
RUN rm -rf /tmp/upstream /tmp/build && \
    jupyterhub-singleuser --version && \
    jupyter lab --version && \
    /usr/local/venv/bin/python -c "import ipykernel, jupyterhub.singleuser" && \
    runuser -u "${NB_USER}" -- test -r /etc/jupyter/jupyter_server_config.py && \
    runuser -u "${NB_USER}" -- test -x /run_jupyter.sh && \
    ldconfig -p | grep 'libnccl\.so\.2 ' > /dev/null && \
    ldconfig -p | grep 'libcudnn\.so\.9 ' > /dev/null && \
    /usr/local/venv/bin/python -I -c "import torch, torchvision, torchaudio; \
        print('torch', torch.__version__, '| cuDNN', torch.backends.cudnn.version(), \
              '| NCCL', torch.cuda.nccl.version())" && \
    test -z "$(find /usr/local/venv -path '*/site-packages/nvidia' -print -quit)"

USER ${NB_UID}:${NB_GID}
ENV HOME=/home/${NB_USER}
WORKDIR /home/${NB_USER}
EXPOSE 8888
CMD ["start-notebook.sh"]
