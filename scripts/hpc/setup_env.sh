#!/bin/sh
### Build the Python environment on the cluster from scripts/hpc/requirements.lock, using uv.
###
###   sh scripts/hpc/setup_env.sh             from the Mac (after sync.sh) or a login node
###   sh scripts/hpc/setup_env.sh --recreate  delete the environment first
###
### Everything, including Python itself and the download cache, stays under $GENEFLOW_WORK.
### geneflow is an editable install of the synced code, so a later sync.sh needs no reinstall.
set -eu
cd "$(dirname "$0")/../.."
. scripts/hpc/config.sh

case "${1:-}" in ""|--recreate) ;; *) echo "unknown option: $1" >&2; exit 2 ;; esac

if ! on_cluster; then
    need_connection
    # A login shell, so that the LSF tools and uv are on PATH there.
    exec $GENEFLOW_SSH "$GENEFLOW_HOST" "GENEFLOW_ENV=$GENEFLOW_ENV GENEFLOW_WORK=$GENEFLOW_WORK \
        bash -lc 'sh $GENEFLOW_WORK/code/scripts/hpc/setup_env.sh ${1:-}'"
fi

command -v uv >/dev/null || { echo "uv not found; see https://docs.astral.sh/uv/" >&2; exit 1; }
export UV_CACHE_DIR="$GENEFLOW_WORK/.uv-cache" UV_PYTHON_INSTALL_DIR="$GENEFLOW_WORK/python"

if [ "${1:-}" = "--recreate" ] && [ -f "$GENEFLOW_ENV/pyvenv.cfg" ]; then rm -rf "$GENEFLOW_ENV"; fi
[ -d "$GENEFLOW_ENV" ] || uv venv --managed-python --python 3.11 "$GENEFLOW_ENV"

py="$GENEFLOW_ENV/bin/python"
# sync, not install: the environment ends up with exactly what the lock lists.
uv pip sync --python "$py" --torch-backend cu126 scripts/hpc/requirements.lock
uv pip install --python "$py" --no-deps -e .
uv pip check --python "$py"
uv pip freeze --python "$py" --exclude-editable > "$GENEFLOW_WORK/logs/env-freeze.txt"
"$py" -c 'import torch, geneflow; print("torch", torch.__version__, "cuda", torch.version.cuda, "geneflow", geneflow.__version__)'
