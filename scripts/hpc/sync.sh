#!/bin/sh
### Copy the working tree, uncommitted changes included, from the Mac to the cluster.
###
###   sh scripts/hpc/sync.sh            copy
###   sh scripts/hpc/sync.sh --dry-run  list what would change
###
### Datasets, checkpoints, logs and the local venv are never sent, and files deleted locally are
### deleted from the remote code directory. The one thing sent from data/ is the paper manifest,
### because it is configuration.
set -eu
cd "$(dirname "$0")/../.."
. scripts/hpc/config.sh

need_connection

DRY=""
[ "${1:-}" = "--dry-run" ] && DRY="--dry-run"

if [ -z "$DRY" ]; then
    $GENEFLOW_SSH "$GENEFLOW_HOST" "mkdir -p $GENEFLOW_WORK/code $GENEFLOW_WORK/logs \
        $GENEFLOW_WORK/checkpoints $GENEFLOW_WORK/runs $GENEFLOW_WORK/data/papers &&
        ln -sfn ../data $GENEFLOW_WORK/code/data && ln -sfn ../logs $GENEFLOW_WORK/code/logs &&
        ln -sfn ../runs $GENEFLOW_WORK/code/runs"
fi

# Leading slashes anchor to the repo root, so src/geneflow/data is still sent.
rsync -e "$GENEFLOW_SSH" -az --delete $DRY -v \
    --exclude=/.git --exclude=/.venv --exclude=/data --exclude=/logs --exclude=/runs \
    --exclude=/checkpoints --exclude=/outputs --exclude=/wandb --exclude='/.gf-*.tgz' \
    --exclude=/.env --exclude=__pycache__ --exclude='*.egg-info' --exclude='.*_cache' \
    --exclude=.DS_Store --exclude='*.h5ad' --exclude='*.ckpt' --exclude='*.pt' \
    ./ "$GENEFLOW_HOST:$GENEFLOW_WORK/code/"

if [ -z "$DRY" ] && [ -f data/papers/manifest.yaml ]; then
    rsync -e "$GENEFLOW_SSH" -az data/papers/manifest.yaml "$GENEFLOW_HOST:$GENEFLOW_WORK/data/papers/"
fi
