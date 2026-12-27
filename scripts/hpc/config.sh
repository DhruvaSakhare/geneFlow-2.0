# Shared settings for scripts/hpc/*.sh. Sourced, not run. Any value can be overridden from the
# environment, e.g.  GENEFLOW_HOST=s225191@login1.gbar.dtu.dk sh scripts/hpc/sync.sh

# Login node: submits jobs, builds the environment, and receives the code, which is under 1 MB.
# Datasets should go through transfer.gbar.dtu.dk instead.
GENEFLOW_HOST="${GENEFLOW_HOST:-s225191@login.hpc.dtu.dk}"

# GBAR logins are interactive (DTU password, plus key and passphrase from outside DTU), so
# connect.sh opens one connection that the other scripts reuse through this socket. BatchMode
# makes them stop instead of prompting when it is not open.
GENEFLOW_SOCKET="${GENEFLOW_SOCKET:-$HOME/.ssh/geneflow-gbar.sock}"
GENEFLOW_SSH="ssh -o BatchMode=yes -o ControlMaster=no -o ControlPath=$GENEFLOW_SOCKET"

# Cluster-side layout. Everything is on /work3; home has a small quota.
#   $GENEFLOW_WORK/code         synced working tree, disposable, overwritten by sync.sh
#   $GENEFLOW_WORK/data         datasets and cached latents, never touched by sync.sh
#   $GENEFLOW_WORK/checkpoints  model checkpoints, one directory per held-out line
#   $GENEFLOW_WORK/venv         the Python environment, built by setup_env.sh
#   $GENEFLOW_WORK/logs         job output, and the rendered script of every submission
GENEFLOW_REMOTE_USER="${GENEFLOW_HOST%@*}"
GENEFLOW_WORK="${GENEFLOW_WORK:-/work3/$GENEFLOW_REMOTE_USER/geneflow2}"
GENEFLOW_ENV="${GENEFLOW_ENV:-$GENEFLOW_WORK/venv}"

on_cluster() { command -v bsub >/dev/null 2>&1; }

need_connection() {
    ssh -O check -o ControlPath="$GENEFLOW_SOCKET" "$GENEFLOW_HOST" 2>/dev/null || {
        echo "not connected to $GENEFLOW_HOST; run: sh scripts/hpc/connect.sh" >&2
        exit 1
    }
}

# Single-quote a value so it survives a shell unchanged.
shquote() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }
