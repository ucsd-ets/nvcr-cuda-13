#!/bin/bash
# Default command. Under JupyterHub (which sets JUPYTERHUB_API_TOKEN) start
# the single-user server; otherwise start plain JupyterLab, e.g. for
# `docker run -p 8888:8888 <image>`. Same choice jupyter/docker-stacks'
# start-notebook.py makes, without its root-only user setup.
#
# Thread counts from the container's CPU limit, for the server and its kernels.
# (/etc/bash.bashrc does this too, through BASH_ENV, but only when the image's
# environment reaches this script.)
. /usr/local/share/parasol/cpu-threads.sh
if [[ -n "${JUPYTERHUB_API_TOKEN:-}" ]]; then
    exec jupyterhub-singleuser "$@"
fi
exec jupyter lab "$@"
