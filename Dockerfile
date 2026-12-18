# CUDA image for UC San Diego DataHub/DSMLP.
#
#   * Base: NVIDIA's CUDA Deep Learning image. NVIDIA installs (and licenses)
#     the CUDA toolkit with nvcc, cuDNN, NCCL, TensorRT and the multi-node
#     networking stack. Nothing below installs or upgrades any of those.
#   * OS packages: the ones ucsd-ets/datahub-docker-stack's
#     datascience-notebook and scipy-ml-notebook images apt-get install, read
#     from their Dockerfiles at build time, plus apt/extra.txt, minus
#     apt/exclude.txt. Upstream changes arrive with the next build.
#   * Python: a uv-managed CPython under /usr/local, read-only to users. Its
#     own site-packages holds the Jupyter stack (upstream's versions) and
#     PyTorch, the way upstream's images use /opt/conda, and its commands are
#     linked into /usr/local/bin. Users make venvs with mkvenv, which reuses
#     the image's packages, or start empty ones with `uv venv`.
#   * PyTorch: official pip wheels running on the base's NVIDIA libraries
#     instead of their own copies, via placeholder packages.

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

# --- Jupyter, in the image's Python itself -----------------------------------
# jupyterhub-singleuser and friends at upstream's versions. They go into the
# interpreter's own site-packages, not a venv, the way upstream's images use
# /opt/conda: a venv's system site packages are always its base interpreter's,
# and mkvenv builds users' venvs on exactly that. It also provides the default
# "Python 3 (ipykernel)" kernel; users register their own venvs as kernels.
# uv marks its Python as externally managed (PEP 668), hence
# --break-system-packages here; the marker stays, reworded, further down.
# Bytecode is precompiled because users can't write .pyc files here.
#
# GPU tools go in alongside, since JupyterLab extensions must live in the
# server's environment (users can't add them from a venv):
#   * jupyterlab-nvdashboard: GPU utilization/memory/PCIe/NVLink charts.
#   * nvitop: `nvitop` in a terminal, plus a Python API for logging metrics.
#   * jupyterlab-nvidia-nsight: run cells under the base image's nsys/ncu.
#     Its Nsight Compute mode imports nvtx in the kernel and otherwise offers
#     to pip install it, which can't work here.
# They're pinned because a labextension built against a newer JupyterLab than
# upstream's is installed without complaint and then silently not loaded
# (Nsight 0.8+ wants JupyterLab >= 4.4; upstream is on 4.2). The smoke test
# below fails the build if any labextension is incompatible.
ARG NVDASHBOARD_VERSION=0.15.0
ARG NVITOP_VERSION=1.7.2
ARG NSIGHT_EXT_VERSION=0.7.1
ARG NVTX_VERSION=0.2.17
RUN set -a && . /usr/local/share/datahub/upstream-versions.env && set +a && \
    uv pip install --no-cache --compile-bytecode \
        --python /usr/local/bin/python3 --break-system-packages \
        "jupyterhub==${JUPYTERHUB_VERSION}" \
        "jupyter_server==${JUPYTERSERVER_VERSION}" \
        "jupyterlab==${JUPYTERLAB_VERSION}" \
        "notebook==${NOTEBOOK_VERSION}" \
        ipykernel \
        "jupyterlab-nvdashboard==${NVDASHBOARD_VERSION}" \
        "nvitop==${NVITOP_VERSION}" \
        "jupyterlab-nvidia-nsight==${NSIGHT_EXT_VERSION}" \
        "nvtx==${NVTX_VERSION}" && \
    "$(python3 -c 'import sysconfig; print(sysconfig.get_path("scripts"))')/jupyter" \
        labextension disable @jupyterlab/extensionmanager-extension && \
    mkdir -p /etc/jupyter

# --- PyTorch on NVIDIA's libraries -------------------------------------------
# PyTorch's pip wheels normally bring their own CUDA, cuDNN and NCCL (~3.3 GB)
# and ignore the base image's. TORCH_VERSION is the release whose pins match
# this base exactly (torch 2.14.x: cuDNN 9.24.0.43, NCCL 2.30.7), so
# scripts/make_system_stubs.py can satisfy those pins with metadata-only
# placeholder wheels, and torch loads NVIDIA's libraries instead. It refuses,
# failing the build, if the base's libraries are older than torch's pins, e.g.
# after bumping TORCH_VERSION without BASE_IMAGE. mkvenv copies the
# placeholders into users' venvs along with every other package; the wheels
# stay in /usr/local/share/datahub/wheels for plain venvs, which can opt in
# with --find-links. (torchaudio has no release after 2.11; 2.11.1 accepts
# torch>=2.11.)
ARG TORCH_VERSION=2.14.1
ARG TORCHVISION_VERSION=0.29.1
ARG TORCHAUDIO_VERSION=2.11.1
COPY scripts/make_system_stubs.py /tmp/build/
RUN wheels=/usr/local/share/datahub/wheels && \
    uv pip install --no-cache --compile-bytecode \
        --python /usr/local/bin/python3 --break-system-packages --no-deps \
        "torch==${TORCH_VERSION}" && \
    python3 -I /tmp/build/make_system_stubs.py --out "${wheels}" && \
    uv pip install --no-cache --compile-bytecode \
        --python /usr/local/bin/python3 --break-system-packages \
        --find-links "${wheels}" \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
        "torchaudio==${TORCHAUDIO_VERSION}" \
        numpy && \
    uv pip check --python /usr/local/bin/python3

# --- Commands, the read-only marker, and mkvenv ------------------------------
# Every command the image's Python installed (jupyter, pip, torchrun, ...) is
# linked into /usr/local/bin rather than adding its bin directory to PATH:
# /usr/local/bin is on every PATH, including ssh sessions, which don't get
# this image's ENV. The PEP 668 marker keeps users from installing into the
# image's Python (and into ~/.local with --user); its message now points at
# mkvenv instead of saying uv manages this Python. mkvenv must run on the
# image's interpreter with -IS (see its docstring).
COPY --chmod=755 scripts/mkvenv /usr/local/bin/mkvenv
RUN scripts="$(python3 -c 'import sysconfig; print(sysconfig.get_path("scripts"))')" && \
    for cmd in "${scripts}"/*; do \
        [[ -e "/usr/local/bin/${cmd##*/}" ]] || ln -s "${cmd}" "/usr/local/bin/${cmd##*/}"; \
    done && \
    sed -i '1s|.*|#!/usr/local/bin/python3 -IS|' /usr/local/bin/mkvenv && \
    marker="$(python3 -c 'import sysconfig; print(sysconfig.get_path("stdlib"))')/EXTERNALLY-MANAGED" && \
    test -f "${marker}" && \
    printf '%s\n' \
        '[externally-managed]' \
        "Error=This image's Python is read-only. Install packages into a venv instead:" \
        "  mkvenv ~/venvs/NAME     (a venv that already has the image's packages)" \
        '  uv venv ~/venvs/NAME    (an empty venv)' \
        '  then: source ~/venvs/NAME/bin/activate' > "${marker}"

# Upstream's Jupyter server settings, and the launcher the upstream GPU image
# ships at /run_jupyter.sh. (/etc/jupyter must exist beforehand: if ADD
# --chmod creates it, the directory gets mode 644 and users can't enter it.)
ADD --chmod=644 ${UPSTREAM_URL}/datascience-notebook/scripts/jupyter_server_config.py /etc/jupyter/jupyter_server_config.py
ADD --chmod=755 ${UPSTREAM_URL}/scipy-ml-notebook/run_jupyter.sh /run_jupyter.sh
COPY --chmod=755 scripts/start-notebook.sh /usr/local/bin/start-notebook.sh

# Bash prompt: show $USER instead of the passwd name. Clusters that force a
# run-as UID write a passwd entry named after the UID ("108"), so \u renders
# "108@host"; ${USER:-\u} uses the USER the pod sets and falls back to \u.
# Covers the system bashrc, the skel copied to new homes, and jovyan's home
# (made from skel above). Fails if Ubuntu's prompt stops matching.
RUN for rc in /etc/bash.bashrc /etc/skel/.bashrc "/home/${NB_USER}/.bashrc"; do \
        grep -q '\\u@' "${rc}" || { echo "no \\u@ prompt in ${rc}" >&2; exit 1; }; \
        sed -i 's/\\u@/${USER:-\\u}@/g' "${rc}"; \
    done

# Smoke test, then drop root. As jovyan: pip can't install into the image's
# Python, and a venv from mkvenv sees every image package as installed (uv
# accepts the image's torch offline) and imports them.
RUN rm -rf /tmp/upstream /tmp/build && \
    jupyterhub-singleuser --version && \
    jupyter lab --version && \
    python3 -c "import ipykernel, jupyterhub.singleuser" && \
    labext="$(jupyter labextension list 2>&1 | sed 's/\x1b\[[0-9;]*m//g')" && \
    srvext="$(jupyter server extension list 2>&1 | sed 's/\x1b\[[0-9;]*m//g')" && \
    { ! grep -q 'not compatible' <<< "${labext}" || \
        { echo "${labext}" >&2; echo "a labextension doesn't fit this JupyterLab (above)" >&2; exit 1; }; } && \
    for ext in jupyterlab-nvdashboard jupyterlab-nvidia-nsight; do \
        grep -Eq "^ +${ext} v[^ ]+ enabled +OK" <<< "${labext}" || \
            { echo "${labext}" >&2; echo "labextension ${ext} not enabled and OK" >&2; exit 1; }; \
        grep -Eq "^ +${ext//-/_} [^ ]+ OK" <<< "${srvext}" || \
            { echo "${srvext}" >&2; echo "server extension ${ext//-/_} not OK" >&2; exit 1; }; \
    done && \
    nvitop --version && \
    python3 -I -c "import pynvml, nvtx, nvitop" && \
    command -v nsys && command -v ncu && \
    runuser -u "${NB_USER}" -- test -r /etc/jupyter/jupyter_server_config.py && \
    runuser -u "${NB_USER}" -- test -x /run_jupyter.sh && \
    ldconfig -p | grep 'libnccl\.so\.2 ' > /dev/null && \
    ldconfig -p | grep 'libcudnn\.so\.9 ' > /dev/null && \
    python3 -I -c "import torch, torchvision, torchaudio; \
        print('torch', torch.__version__, '| cuDNN', torch.backends.cudnn.version(), \
              '| NCCL', torch.cuda.nccl.version())" && \
    site="$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" && \
    test ! -e "${site}/nvidia" && \
    { runuser -u "${NB_USER}" -- pip install --no-index --user six 2>&1 || true; } | \
        grep -q externally-managed-environment && \
    runuser -u "${NB_USER}" -- bash -eo pipefail -c " \
        mkvenv /tmp/mkvenv-smoke; \
        /tmp/mkvenv-smoke/bin/python -c 'import _mkvenv_check as c, torch, ipykernel; assert c.fresh()'; \
        uv pip install --offline --python /tmp/mkvenv-smoke/bin/python 'torch==${TORCH_VERSION}'; \
        test \$(ls -d ${site}/*.dist-info | wc -l) -eq \
             \$(grep -l mkvenv-stub /tmp/mkvenv-smoke/lib/python3*/site-packages/*.dist-info/INSTALLER | wc -l)" && \
    rm -rf /tmp/mkvenv-smoke "/home/${NB_USER}/.cache"

USER ${NB_UID}:${NB_GID}
ENV HOME=/home/${NB_USER}
WORKDIR /home/${NB_USER}
EXPOSE 8888
CMD ["start-notebook.sh"]
