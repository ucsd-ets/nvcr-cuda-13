# CUDA image for UC San Diego PARASOL.
#
#   * Base: NVIDIA's CUDA Deep Learning image. NVIDIA installs (and licenses)
#     the CUDA toolkit with nvcc, cuDNN, NCCL, TensorRT and the multi-node
#     networking stack. Nothing below installs or upgrades any of those.
#   * OS packages: the ones ucsd-ets/datahub-docker-stack's
#     datascience-notebook and scipy-ml-notebook images apt-get install, read
#     from their Dockerfiles at build time, plus apt/extra.txt and
#     apt/research.txt (debuggers, libraries and tools for research code),
#     minus apt/exclude.txt. Upstream changes arrive with the next build.
#   * micromamba, for conda environments in users' home directories, from
#     conda-forge only.
#   * Python: a uv-managed CPython under /usr/local, read-only to users. Its
#     own site-packages holds the Jupyter stack (upstream's versions),
#     PyTorch, and the data, NLP and deep learning libraries listed in
#     python/requirements.txt, the way upstream's images use /opt/conda. Its
#     commands are linked into /usr/local/bin. Users make venvs with mkvenv,
#     which reuses the image's packages, or start empty ones with `uv venv`.
#   * PyTorch: official pip wheels running on the base's NVIDIA libraries
#     instead of their own copies, via placeholder packages.

ARG BASE_IMAGE=nvcr.io/nvidia/cuda-dl-base:26.07-cuda13.3-devel-ubuntu24.04
ARG UV_VERSION=0.13.17

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# --- Man pages for the base image's own packages (build stage) ---------------
# Ubuntu's container images install packages without man pages (path-exclude
# in /etc/dpkg/dpkg.cfg.d/excludes). The image below relaxes that rule for
# what it installs, but the base image's own packages (coreutils, bash, gcc,
# ...) would still have none, and reinstalling them there would put a second
# copy of every file they hold into the image (about 270 MB) to restore 7
# MB. So this stage downloads those packages and keeps only their man pages,
# for the image to copy in. English pages only (/usr/share/man/man*).
#   * Only Ubuntu's archive is asked: NVIDIA's packages are left alone.
#   * Where the archive no longer has the installed version because Ubuntu
#     has released an update since, the update's man pages are used (updates
#     rarely change them). The build log counts each kind.
FROM ${BASE_IMAGE} AS manpages
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN export LC_ALL=C && \
    mkdir -p /manpages/usr/share/man /debs && chown _apt /debs && \
    grep -H '^/usr/share/man/man[^/]*/.' /var/lib/dpkg/info/*.list | sed 's/\.list:/\t/' | \
        while IFS=$'\t' read -r pkg path; do \
            [[ -e "${path}" || -L "${path}" ]] || echo "${pkg##*/}"; \
        done | sed 's/:.*//' | sort -u > /tmp/missing && \
    apt-get update && \
    if [[ -s /tmp/missing ]]; then \
        xargs -a /tmp/missing apt-cache madison | \
            awk -F' *[|] *' '$3 ~ /ubuntu\.com/ {sub(/^ +/, "", $1); print $1, $2}' | \
            sort -u > /tmp/ubuntu-versions; \
    else \
        : > /tmp/ubuntu-versions; \
    fi && \
    exact=0 && updated=0 && skipped=0 && \
    while read -r pkg; do \
        installed="$(dpkg-query -W -f '${Version}' "${pkg}")"; \
        newest=; \
        while read -r _ version; do \
            if [[ "${version}" == "${installed}" ]]; then newest="${installed}"; break; fi; \
            if dpkg --compare-versions "${version}" gt "${newest:-${installed}}"; then newest="${version}"; fi; \
        done < <(awk -v p="${pkg}" '$1 == p' /tmp/ubuntu-versions); \
        if [[ "${newest}" == "${installed}" ]]; then exact=$((exact + 1)); \
        elif [[ -n "${newest}" ]]; then updated=$((updated + 1)); \
        else skipped=$((skipped + 1)); continue; fi; \
        echo "${pkg}=${newest}"; \
    done < /tmp/missing > /tmp/download && \
    echo "manpages: ${exact} packages at their installed version, ${updated} from a newer Ubuntu update," \
         "${skipped} skipped (not from Ubuntu's archive)" && \
    if [[ -s /tmp/download ]]; then \
        (cd /debs && xargs -a /tmp/download apt-get download -q); \
    fi && \
    for deb in /debs/*.deb; do \
        [[ -e "${deb}" ]] || continue; \
        rm -rf /tmp/x && dpkg-deb -x "${deb}" /tmp/x && \
        if compgen -G '/tmp/x/usr/share/man/man*' > /dev/null; then \
            cp -a /tmp/x/usr/share/man/man* /manpages/usr/share/man/; \
        fi || exit 1; \
    done && \
    du -sh /manpages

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

# The final package list and the upstream versions this image follows
# (Jupyter's, and pandas', statsmodels', bottleneck's and numexpr's) are kept
# in /usr/local/share/parasol/ for reference. The build fails if apt would
# change or remove any package NVIDIA (or its networking vendors) installed.
#
# Man pages: the base image's own packages get theirs from the manpages stage
# above; the dpkg rule that drops them is relaxed first, so that what's
# installed here keeps its man pages (English only, as from that stage).
# A package this step upgrades replaces the copied pages with its own. Docs
# (/usr/share/doc) stay excluded.
COPY --from=manpages /manpages/usr/share/man/ /usr/share/man/
RUN if [[ -f /etc/dpkg/dpkg.cfg.d/excludes ]]; then \
        sed -i 's|^path-exclude=/usr/share/man/\*$|&\npath-include=/usr/share/man/man*|' \
            /etc/dpkg/dpkg.cfg.d/excludes; \
    fi && \
    if [[ "$(dpkg-divert --truename /usr/bin/man)" != /usr/bin/man ]]; then \
        rm -f /usr/bin/man && dpkg-divert --quiet --remove --rename /usr/bin/man; \
    fi && \
    mkdir -p /usr/local/share/parasol && \
    python3 -I /tmp/build/extract_upstream.py \
        --dockerfile /tmp/upstream/datascience-notebook.Dockerfile \
        --dockerfile /tmp/upstream/scipy-ml-notebook.Dockerfile \
        --extra /tmp/build/apt/extra.txt \
        --extra /tmp/build/apt/research.txt \
        --exclude /tmp/build/apt/exclude.txt \
        --apt-out /usr/local/share/parasol/apt-packages.txt \
        --arg JUPYTERHUB_VERSION --arg JUPYTERSERVER_VERSION \
        --arg JUPYTERLAB_VERSION --arg NOTEBOOK_VERSION \
        --arg PANDAS_VERSION --arg STATSMODELS_VERSION \
        --arg BOTTLENECK_VERSION --arg NUMEXPR_VERSION \
        --args-out /usr/local/share/parasol/upstream-versions.env \
        --check-arg "PYTHON_VERSION=python-${PYTHON_VERSION}" && \
    echo "UPSTREAM_REF=${UPSTREAM_REF}" >> /usr/local/share/parasol/upstream-versions.env && \
    dpkg-query -W -f '${Package}=${Version}\t${Maintainer}\n' | \
        awk -F'\t' 'tolower($2) !~ /ubuntu/ {print $1}' | sort > /tmp/vendor-packages && \
    apt-get update && \
    xargs -a /usr/local/share/parasol/apt-packages.txt \
        apt-get install -y --no-install-recommends && \
    if [[ -s /tmp/vendor-packages ]]; then \
        dpkg-query -W -f '${Package}=${Version}\n' $(cut -d= -f1 /tmp/vendor-packages) | sort | \
            diff -u /tmp/vendor-packages - || \
            { echo "apt changed NVIDIA-installed packages (diff above); add the package that pulled them in to apt/exclude.txt" >&2; exit 1; }; \
    fi && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* /tmp/vendor-packages

# --- OS tweaks upstream makes outside apt-get (mirrored by hand) -------------
#   datascience-notebook: let non-root users run screen
#   scipy-ml-notebook: libncurses.so.5 / libtinfo.so.5 compat links (Stata 17)
#   jupyter/docker-stacks: en_US.UTF-8 locale
#   apt/research.txt: Ubuntu names fd-find's command fdfind; link it as fd
#   apt/research.txt: cap ccache's cache (~/.cache/ccache, which meson builds
#     fill by themselves) at 1 GB per user instead of 5 GB; `ccache -M` sets
#     a user's own limit
RUN ln -s /usr/bin/fdfind /usr/local/bin/fd && \
    printf '%s\n' \
        "# This image's limit for each user's ccache cache (ccache's default: 5 GB)." \
        '# `ccache -M SIZE` sets your own, in ~/.config/ccache/ccache.conf.' \
        'max_size = 1G' > /etc/ccache.conf && \
    if dpkg -s screen >/dev/null 2>&1; then \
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

# --- micromamba, plus gh and rclone ------------------------------------------
# micromamba is one static binary that creates conda environments without
# root, e.g. from a project's environment.yml. The system config
# (/etc/conda/.condarc) puts what users make in ~/micromamba: environments in
# ~/micromamba/envs and the package cache in ~/micromamba/pkgs (unless
# CONDA_PKGS_DIRS says otherwise), instead of the hidden ~/.local/share/mamba,
# so it's visible when a home directory fills up. (micromamba 2.x ignores
# root_prefix in config files.) It uses conda-forge only:
# "defaults", which environment.yml files often list, is redirected to
# conda-forge, because Anaconda's own channels need a paid license at UC San
# Diego's size. The bash hook in /etc/bash.bashrc (below) makes
# `micromamba activate` work without `micromamba shell init`.
#
# micromamba comes from conda-forge too (checked against its sha256). It
# then fetches gh and rclone, because Ubuntu's are years old (gh 2.45, rclone
# 1.60, whose cloud logins have since changed). Both are single static
# binaries, so they and their man pages are copied to /usr/local and the
# conda environment they came in is deleted. That environment, micromamba's
# package cache and its HOME files all go in /tmp/mamba-build; otherwise the
# system config would put ~500 MB of cache in /root.
# linux-64 only; for arm64 builds, add the linux-aarch64 file and sha256.
# (The versions aren't named RCLONE_VERSION and GH_VERSION: build ARGs are
# environment variables in later RUN steps, and rclone reads every RCLONE_*
# variable as an option.)
ARG MICROMAMBA_PKG=micromamba-2.10.0-0.tar.bz2
ARG MICROMAMBA_SHA256=9a97976244929bbae28fb1fae504e74a3e7e6d1932870e3a03321f01b7fbd07b
ARG TOOLS_GH_VERSION=2.108.0
ARG TOOLS_RCLONE_VERSION=1.76.0
RUN [[ "$(uname -m)" == x86_64 ]] || \
        { echo "micromamba: MICROMAMBA_PKG is linux-64 only; add the $(uname -m) build" >&2; exit 1; } && \
    curl -fsSL -o /tmp/micromamba.tar.bz2 \
        "https://conda.anaconda.org/conda-forge/linux-64/${MICROMAMBA_PKG}" && \
    echo "${MICROMAMBA_SHA256}  /tmp/micromamba.tar.bz2" | sha256sum -c - && \
    tar -xjf /tmp/micromamba.tar.bz2 -C /usr/local bin/micromamba && \
    rm /tmp/micromamba.tar.bz2 && \
    mkdir -p /etc/conda && \
    printf '%s\n' \
        '# System micromamba settings; see this image'"'"'s README. ~/.condarc adds to them.' \
        'envs_dirs:' \
        '  - ~/micromamba/envs' \
        'pkgs_dirs:' \
        '  - ~/micromamba/pkgs' \
        'channels:' \
        '  - conda-forge' \
        'default_channels:' \
        '  - conda-forge' \
        'channel_priority: strict' > /etc/conda/.condarc && \
    HOME=/tmp/mamba-build CONDA_PKGS_DIRS=/tmp/mamba-build/pkgs \
        micromamba create -y -q -r /tmp/mamba-build/root -p /tmp/mamba-build/tools \
        "gh=${TOOLS_GH_VERSION}" "rclone=${TOOLS_RCLONE_VERSION}" && \
    install -m 755 /tmp/mamba-build/tools/bin/gh /tmp/mamba-build/tools/bin/rclone /usr/local/bin/ && \
    install -d /usr/local/share/man/man1 && \
    install -m 644 /tmp/mamba-build/tools/share/man/man1/*.1 /usr/local/share/man/man1/ && \
    rm -rf /tmp/mamba-build && \
    mandb -q

# --- kubectl, from Kubernetes' own release site ------------------------------
# Not Ubuntu's (or conda-forge's): dl.k8s.io is where Kubernetes publishes its
# releases. TOOLS_KUBECTL_VERSION=stable (the default) takes whatever
# dl.k8s.io/release/stable.txt names at build time, i.e. the latest stable
# release; set it to a tag such as v1.35.0 to pin one. kubectl only talks to
# API servers within one minor version of itself, so if PARASOL's cluster lags
# far behind, pin it to the cluster's minor. The binary is checked against
# the sha256 Kubernetes publishes next to it, and bash completion is added.
ARG TOOLS_KUBECTL_VERSION=stable
RUN case "$(uname -m)" in \
        x86_64) arch=amd64 ;; \
        aarch64) arch=arm64 ;; \
        *) echo "kubectl: no build for $(uname -m)" >&2; exit 1 ;; \
    esac && \
    version="${TOOLS_KUBECTL_VERSION}" && \
    if [[ "${version}" == stable ]]; then \
        version="$(curl -fsSL https://dl.k8s.io/release/stable.txt)"; \
    fi && \
    [[ "${version}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || \
        { echo "kubectl: bad version '${version}'" >&2; exit 1; } && \
    echo "kubectl: ${version} (${arch})" && \
    curl -fsSL -o /tmp/kubectl "https://dl.k8s.io/release/${version}/bin/linux/${arch}/kubectl" && \
    echo "$(curl -fsSL "https://dl.k8s.io/release/${version}/bin/linux/${arch}/kubectl.sha256")  /tmp/kubectl" | \
        sha256sum -c - && \
    install -m 755 /tmp/kubectl /usr/local/bin/kubectl && \
    rm /tmp/kubectl && \
    install -d /usr/share/bash-completion/completions && \
    kubectl completion bash > /usr/share/bash-completion/completions/kubectl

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
#
# meson, the build system, goes in here too, from PyPI: Ubuntu's package
# would bring Ubuntu's Python 3.12 as /usr/bin/python3. It builds with the
# ninja from apt/research.txt, and its command is linked into /usr/local/bin
# with the others below.
#
# JupyterLab's extension manager is off. Its panel is disabled, as upstream
# does, and the server runs the read-only manager
# (/etc/jupyter/jupyter_lab_config.json), since users can't install into this
# Python anyway. The default PyPI manager in upstream's JupyterLab 4.2.4
# passes httpx a `proxies` argument that httpx 0.28 removed, so it crashes at
# startup, logs a traceback in every server's log and falls back to read-only.
# LabApp reads this setting from jupyter_lab_config, not from
# jupyter_server_config.d/. The smoke test starts a server and fails on a
# traceback.
ARG NVDASHBOARD_VERSION=0.15.0
ARG NVITOP_VERSION=1.7.2
ARG NSIGHT_EXT_VERSION=0.7.1
ARG NVTX_VERSION=0.2.17
ARG MESON_VERSION=1.12.1
RUN set -a && . /usr/local/share/parasol/upstream-versions.env && set +a && \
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
        "nvtx==${NVTX_VERSION}" \
        "meson==${MESON_VERSION}" && \
    "$(python3 -c 'import sysconfig; print(sysconfig.get_path("scripts"))')/jupyter" \
        labextension disable @jupyterlab/extensionmanager-extension && \
    mkdir -p /etc/jupyter && \
    printf '%s\n' '{"LabApp": {"extension_manager": "readonly"}}' > /etc/jupyter/jupyter_lab_config.json

# --- PyTorch on NVIDIA's libraries -------------------------------------------
# PyTorch's pip wheels normally bring their own CUDA, cuDNN and NCCL (~3.3 GB)
# and ignore the base image's. TORCH_VERSION is the release whose pins match
# this base exactly (torch 2.14.x: cuDNN 9.24.0.43, NCCL 2.30.7), so
# scripts/make_system_stubs.py can satisfy those pins with metadata-only
# placeholder wheels, and torch loads NVIDIA's libraries instead. It refuses,
# failing the build, if the base's libraries are older than torch's pins, e.g.
# after bumping TORCH_VERSION without BASE_IMAGE. mkvenv copies the
# placeholders into users' venvs along with every other package; the wheels
# stay in /usr/local/share/parasol/wheels for plain venvs, which can opt in
# with --find-links. (torchaudio has no release after 2.11; 2.11.1 accepts
# torch>=2.11.)
ARG TORCH_VERSION=2.14.1
ARG TORCHVISION_VERSION=0.29.1
ARG TORCHAUDIO_VERSION=2.11.1
COPY scripts/make_system_stubs.py /tmp/build/
RUN wheels=/usr/local/share/parasol/wheels && \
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

# --- Data, NLP and deep learning libraries -----------------------------------
# python/requirements.txt: what upstream's scipy-ml-notebook offers for data
# work, NLP and deep learning with PyTorch, without TensorFlow (that file says
# what else is left out and why). They go into the image's Python like
# Jupyter and PyTorch, so the default kernel has them and mkvenv venvs reuse
# them. The list stays in /usr/local/share/parasol/ for reference.
#   * pandas, statsmodels, bottleneck and numexpr are at upstream's versions,
#     read from its Dockerfile like the Jupyter versions.
#   * ipywidgets (with jupyterlab_widgets), ipympl and plotly are pinned:
#     they carry JupyterLab extensions, with the risk the Jupyter step above
#     describes. The smoke test checks that all three are enabled and OK.
#   * torch, torchvision, torchaudio and the placeholders for NVIDIA's
#     libraries, the Jupyter versions, the GPU tools and meson are passed as
#     constraints: if a library here needs a different version of one, the
#     build fails instead of replacing it (a torch from PyPI would also bring
#     its own CUDA). Other packages already installed may move to fit, e.g.
#     numpy, since numba often trails new numpy releases by a few months;
#     `uv pip check` then checks the whole environment.
ARG IPYWIDGETS_VERSION=8.1.8
ARG JUPYTERLAB_WIDGETS_VERSION=3.0.16
ARG IPYMPL_VERSION=0.10.0
ARG PLOTLY_VERSION=7.2.0
COPY python/requirements.txt /usr/local/share/parasol/python-requirements.txt
RUN set -a && . /usr/local/share/parasol/upstream-versions.env && set +a && \
    constraints=/tmp/build/python-constraints.txt && \
    { uv pip freeze --python /usr/local/bin/python3 | grep -E '^[^=]+==[^=]+\+system$' > "${constraints}" || \
        { echo "no +system placeholders installed to keep (see the PyTorch step)" >&2; exit 1; }; } && \
    printf '%s\n' \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
        "torchaudio==${TORCHAUDIO_VERSION}" \
        "jupyterhub==${JUPYTERHUB_VERSION}" \
        "jupyter-server==${JUPYTERSERVER_VERSION}" \
        "jupyterlab==${JUPYTERLAB_VERSION}" \
        "notebook==${NOTEBOOK_VERSION}" \
        "jupyterlab-nvdashboard==${NVDASHBOARD_VERSION}" \
        "nvitop==${NVITOP_VERSION}" \
        "jupyterlab-nvidia-nsight==${NSIGHT_EXT_VERSION}" \
        "nvtx==${NVTX_VERSION}" \
        "meson==${MESON_VERSION}" \
        "pandas==${PANDAS_VERSION}" \
        "statsmodels==${STATSMODELS_VERSION}" \
        "bottleneck==${BOTTLENECK_VERSION}" \
        "numexpr==${NUMEXPR_VERSION}" \
        "ipywidgets==${IPYWIDGETS_VERSION}" \
        "jupyterlab-widgets==${JUPYTERLAB_WIDGETS_VERSION}" \
        "ipympl==${IPYMPL_VERSION}" \
        "plotly==${PLOTLY_VERSION}" >> "${constraints}" && \
    uv pip install --no-cache --compile-bytecode \
        --python /usr/local/bin/python3 --break-system-packages \
        --find-links /usr/local/share/parasol/wheels \
        --constraint "${constraints}" \
        -r /usr/local/share/parasol/python-requirements.txt && \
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

# Keep packages in ~/.local/lib/pythonX.Y/site-packages (left in persistent
# home directories by older images or `pip install --user` elsewhere) off
# sys.path, so they can't shadow the image's packages. Applies to the image's
# Python, to mkvenv venvs (which see the image's site-packages) and to
# micromamba environments.
ENV PYTHONNOUSERSITE=1

# Upstream's Jupyter server settings, and the launcher the upstream GPU image
# ships at /run_jupyter.sh. (/etc/jupyter must exist beforehand: if ADD
# --chmod creates it, the directory gets mode 644 and users can't enter it.)
ADD --chmod=644 ${UPSTREAM_URL}/datascience-notebook/scripts/jupyter_server_config.py /etc/jupyter/jupyter_server_config.py
ADD --chmod=755 ${UPSTREAM_URL}/scipy-ml-notebook/run_jupyter.sh /run_jupyter.sh
COPY --chmod=755 scripts/start-notebook.sh /usr/local/bin/start-notebook.sh
COPY --chmod=644 scripts/cpu-threads.sh /usr/local/share/parasol/cpu-threads.sh

# Bash prompt: show $USER instead of the passwd name. Clusters that force a
# run-as UID write a passwd entry named after the UID ("108"), so \u renders
# "108@host"; ${USER:-\u} uses the USER the pod sets and falls back to \u.
# Covers the system bashrc, the skel copied to new homes, and jovyan's home
# (made from skel above). Fails if Ubuntu's prompt stops matching.
#
# The system bashrc also gets, first, the CPU-limit thread counts
# (scripts/cpu-threads.sh) and PYTHONNOUSERSITE (for ssh sessions, which miss
# the ENV above) -- first so non-interactive bash, which reads it through the
# base image's BASH_ENV, gets them too -- and, last, micromamba's shell hook
# for interactive shells.
RUN for rc in /etc/bash.bashrc /etc/skel/.bashrc "/home/${NB_USER}/.bashrc"; do \
        grep -q '\\u@' "${rc}" || { echo "no \\u@ prompt in ${rc}" >&2; exit 1; }; \
        sed -i 's/\\u@/${USER:-\\u}@/g' "${rc}"; \
    done && \
    sed -i '1i . /usr/local/share/parasol/cpu-threads.sh' /etc/bash.bashrc && \
    sed -i '2i export PYTHONNOUSERSITE=1' /etc/bash.bashrc && \
    printf '%s\n' '' \
        '# micromamba activate/deactivate without `micromamba shell init`' \
        'eval "$(/usr/local/bin/micromamba shell hook -s bash)"' >> /etc/bash.bashrc

# --- The image's name, for mkvenv ------------------------------------------
# One line in /usr/local/share/parasol/image naming this build. mkvenv records
# it in each venv and shows it, next to the running image's, whenever a venv
# doesn't match the image. The image can't know its own digest, so this is the
# tag and commit CI passes in (.github/workflows/docker.yml); a local build
# without them says "local build". Declared here so they invalidate only the
# layers below.
ARG IMAGE_REF=
ARG IMAGE_REVISION=
RUN info="built $(date -u +%Y-%m-%dT%H:%MZ)" && \
    if [[ -n "${IMAGE_REVISION}" ]]; then info="git ${IMAGE_REVISION:0:12}, ${info}"; fi && \
    echo "${IMAGE_REF:-local build} (${info})" > /usr/local/share/parasol/image

# Smoke test, then drop root. As jovyan: a JupyterLab server starts, with the
# read-only extension manager and no traceback (in a throwaway HOME, so no
# cookie secret or runtime files stay in the image), the libraries import
# (numba and matplotlib write caches on import, which as jovyan land in its
# home, emptied at the end, instead of in the image's site-packages), pip
# can't install into the image's Python, and a venv from mkvenv sees every
# image package as installed (uv accepts the image's torch offline) and
# imports them.
#
# The interpreter's file is also touched here, once per build, for mkvenv's
# image check under uv (see mkvenv's docstring). uv starts a venv's Python to
# inspect it, which runs the check, but keeps the answer in ~/.cache/uv until
# that file's change time differs. Home directories outlive the image, so
# without the touch `uv pip` would use a venv's out-of-date stubs unchecked
# whenever the layer holding Python wasn't rebuilt. The touch costs this
# layer a copy of the interpreter (about 30 MB). The test around it is a venv
# with out-of-date stubs and a warm uv cache: uv must leave it alone before
# the touch and have it updated after. If a new uv fails the first half, it
# no longer caches and the touch can go.
RUN rm -rf /tmp/upstream /tmp/build && \
    [[ -s /usr/local/share/parasol/image ]] && \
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
    for ext in @jupyter-widgets/jupyterlab-manager jupyter-matplotlib jupyterlab-plotly; do \
        grep -Eq "^ +${ext} v[^ ]+ enabled +OK" <<< "${labext}" || \
            { echo "${labext}" >&2; echo "labextension ${ext} not enabled and OK" >&2; exit 1; }; \
    done && \
    nvitop --version && \
    gdb --version > /dev/null && valgrind --version > /dev/null && \
    [[ "$(runuser -u "${NB_USER}" -- ccache -k max_size)" == "1.0 GB" ]] && \
    ldconfig -p | grep 'libopenblas\.so\.0 ' > /dev/null && \
    fd --version && gh --version && rclone version && micromamba --version && \
    kubectl version --client && \
    man -w ls bash git gh rclone > /dev/null && man -w 3 printf > /dev/null && \
    grep -q 'the stupid content tracker' <<< "$(man -P cat git 2>&1)" && \
    sh -n /usr/local/share/parasol/cpu-threads.sh && bash -n /usr/local/share/parasol/cpu-threads.sh && \
    [[ "$(head -n 1 /etc/bash.bashrc)" == ". /usr/local/share/parasol/cpu-threads.sh" ]] && \
    if grep -qs '^max ' /sys/fs/cgroup/cpu.max || grep -qsx -- -1 /sys/fs/cgroup/cpu/cpu.cfs_quota_us; then \
        env -u OMP_NUM_THREADS -u OPENBLAS_NUM_THREADS -u MKL_NUM_THREADS bash -euc \
            '[[ -z "${OMP_NUM_THREADS+x}${OPENBLAS_NUM_THREADS+x}${MKL_NUM_THREADS+x}" ]]'; \
    fi && \
    mminfo="$(runuser -u "${NB_USER}" -- micromamba info)" && \
    grep -Eq "envs directories : /home/${NB_USER}/micromamba/envs$" <<< "${mminfo}" && \
    grep -Eq "package cache : /home/${NB_USER}/micromamba/pkgs$" <<< "${mminfo}" && \
    [[ "$(runuser -u "${NB_USER}" -- bash -ic 'type -t micromamba' 2>/dev/null)" == function ]] && \
    runuser -u "${NB_USER}" -- bash -eo pipefail -c " \
        cd \"\$(mktemp -d)\"; \
        printf '%s\n' \"project('smoke', 'c')\" \"executable('smoke', 'smoke.c')\" > meson.build; \
        echo 'int main(void) { return 0; }' > smoke.c; \
        meson setup build; meson compile -C build; ./build/smoke; \
        rm -rf \"\${PWD}\"" && \
    python3 -I -c "import pynvml, nvtx, nvitop" && \
    command -v nsys && command -v ncu && \
    runuser -u "${NB_USER}" -- test -r /etc/jupyter/jupyter_server_config.py && \
    runuser -u "${NB_USER}" -- test -x /run_jupyter.sh && \
    runuser -u "${NB_USER}" -- bash -eo pipefail -c " \
        export HOME=\"\$(mktemp -d)\"; cd \"\${HOME}\"; \
        jupyter lab --no-browser --ip=127.0.0.1 --port=18888 --IdentityProvider.token=smoke > server.log 2>&1 & \
        pid=\$!; \
        for _ in \$(seq 60); do curl -fsS -o /dev/null 'http://127.0.0.1:18888/api/status?token=smoke' && break; sleep 1; done; \
        kill \"\${pid}\"; wait \"\${pid}\" || true; \
        grep -q \"Extension Manager is 'readonly'\" server.log && ! grep -q Traceback server.log || \
            { cat server.log >&2; echo 'jupyter lab: extension manager not read-only, or a traceback at startup' >&2; exit 1; }; \
        rm -rf \"\${HOME}\"" && \
    ldconfig -p | grep 'libnccl\.so\.2 ' > /dev/null && \
    ldconfig -p | grep 'libcudnn\.so\.9 ' > /dev/null && \
    python3 -I -c "import torch, torchvision, torchaudio; \
        print('torch', torch.__version__, '| cuDNN', torch.backends.cudnn.version(), \
              '| NCCL', torch.cuda.nccl.version())" && \
    runuser -u "${NB_USER}" -- python3 -I -c "import pandas, pyarrow, scipy, sklearn, statsmodels.api, \
        numexpr, bottleneck, tables, h5py, openpyxl, xlrd, dask.dataframe, distributed, numba, Cython, \
        cloudpickle, dill, bs4, sympy, skimage, umap, datascience, matplotlib.pyplot, seaborn, plotly, \
        bokeh, altair, ipywidgets, ipympl, tqdm, nltk, transformers, tokenizers, datasets, \
        huggingface_hub, safetensors, accelerate, sentence_transformers, spacy, any_llm, \
        timm, tensorboard, cv2, pycocotools, einops; \
        from torch.utils.tensorboard import SummaryWriter; \
        assert transformers.is_torch_available(), 'transformers cannot use torch'; \
        assert hasattr(cv2, 'xfeatures2d'), 'cv2 is not the contrib build'; \
        nlp = spacy.load('en_core_web_sm'); \
        assert spacy.util.is_compatible_version(spacy.__version__, nlp.meta['spacy_version']), \
            f'en_core_web_sm wants spaCy {nlp.meta[\"spacy_version\"]}, not {spacy.__version__}'; \
        assert nlp('UC San Diego is in California.').ents, 'spaCy found no entities'" && \
    site="$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" && \
    test ! -e "${site}/nvidia" && \
    { runuser -u "${NB_USER}" -- pip install --no-index --user six 2>&1 || true; } | \
        grep -q externally-managed-environment && \
    runuser -u "${NB_USER}" -- bash -eo pipefail -c " \
        mkvenv /tmp/mkvenv-smoke; \
        /tmp/mkvenv-smoke/bin/python -c 'import _mkvenv_check as c, torch, ipykernel; assert c.fresh()'; \
        grep -qxF \"last=\$(cat /usr/local/share/parasol/image)\" /tmp/mkvenv-smoke/.mkvenv-image; \
        uv pip install --offline --python /tmp/mkvenv-smoke/bin/python 'torch==${TORCH_VERSION}'; \
        test \$(ls -d ${site}/*.dist-info | wc -l) -eq \
             \$(grep -l mkvenv-stub /tmp/mkvenv-smoke/lib/python3*/site-packages/*.dist-info/INSTALLER | wc -l); \
        sed -i \"s/^EXPECTED = .*/EXPECTED = 'stale'/\" /tmp/mkvenv-smoke/lib/python3*/site-packages/_mkvenv_check.py; \
        uv pip list --python /tmp/mkvenv-smoke/bin/python > /dev/null; \
        rc=0; /tmp/mkvenv-smoke/bin/python -c pass 2> /dev/null || rc=\$?; \
        [[ \${rc} -eq 3 ]] || { echo \"a venv with out-of-date stubs: its python exited \${rc}, not 3\" \
            '(if 0, uv inspected the venv again without the touch below)' >&2; exit 1; }" && \
    touch -c "$(readlink -f /usr/local/bin/python3)" && \
    runuser -u "${NB_USER}" -- bash -eo pipefail -c " \
        uv pip list --python /tmp/mkvenv-smoke/bin/python > /dev/null; \
        /tmp/mkvenv-smoke/bin/python -c pass || \
            { echo 'uv pip did not get the out-of-date venv updated after the interpreter was touched' >&2; exit 1; }" && \
    rm -rf /tmp/mkvenv-smoke "/home/${NB_USER}/.cache"

USER ${NB_UID}:${NB_GID}
ENV HOME=/home/${NB_USER}
WORKDIR /home/${NB_USER}
EXPOSE 8888
CMD ["start-notebook.sh"]
