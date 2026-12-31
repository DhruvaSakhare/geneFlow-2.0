#!/bin/sh
### Submit a geneFlow job to GBAR. Works from the Mac (syncs first, then submits over ssh) and
### from a login node.
###
###   sh scripts/hpc/submit.sh check                      tiny job: print the config and exit
###   sh scripts/hpc/submit.sh preflight                  THE GATE: run before any scored run
###   sh scripts/hpc/submit.sh train --held-out-line K562
###   sh scripts/hpc/submit.sh train --config configs/train/default.yaml --wall 12:00
###   sh scripts/hpc/submit.sh pretrain --held-out-line HepG2
###   sh scripts/hpc/submit.sh finetune --pretrained CKPT
###   sh scripts/hpc/submit.sh baselines                  the score table geneFlow has to beat
###   sh scripts/hpc/submit.sh encode
###   sh scripts/hpc/submit.sh path/to/job.sh --set NAME=VALUE
###
### The two-stage regime is two jobs, in this order:
###
###   sh scripts/hpc/submit.sh pretrain --held-out-line HepG2
###   sh scripts/hpc/submit.sh finetune --pretrained /work3/$USER/geneflow2/checkpoints/pretrain/HepG2/best.pt
###
### Each stage loads one unit family only (log1p counts, then NTC z-scores), so they never share
### a gradient step and train.allow_mixed_units is not involved. Pick a stage's config with
### --config; the default follows the mode.
###
###   --config FILE         geneflow config    (default: follows the mode, see CONFIG below)
###   --held-out-line LINE  cell line to hold out
###   --pretrained CKPT     finetune only: the stage-one checkpoint to start from
###   --set NAME=VALUE      any other variable the job script reads; repeatable
###   --name NAME           job name
###   --queue Q  --wall HH:MM  --cores N  --mem 16GB      override the script's #BSUB lines
###                                                       (--mem is per core, as LSF counts it)
###   --no-sync             skip the sync, from the Mac
###   --dry-run             print the script and the bsub command without submitting
###
### Settings are written into the submitted script instead of being passed with `bsub -env`,
### so they do not depend on LSF propagating the environment. The exact script of every
### submission is kept in logs/submitted/.
set -eu
cd "$(dirname "$0")/../.."
. scripts/hpc/config.sh

usage() { sed -n 's/^### \{0,1\}//p' "$0"; }
need() { [ "$#" -ge 2 ] || { echo "$1 needs a value" >&2; exit 2; }; }

[ $# -gt 0 ] || { usage; exit 2; }
case "$1" in
    -h|--help) usage; exit 0 ;;
    check)    template=scripts/hpc/check.sh ;;
    preflight) template=scripts/hpc/preflight.sh ;;
    train)    template=scripts/train.sh ;;
    pretrain) template=scripts/hpc/pretrain.sh ;;
    finetune) template=scripts/hpc/finetune.sh ;;
    baselines) template=scripts/hpc/baselines.sh ;;
    encode)   template=scripts/encode.sh ;;
    *)      template=$1 ;;
esac
job=$1
shift
[ -f "$template" ] || { echo "no job script: $template" >&2; exit 2; }

original=""
for arg in "$job" "$@"; do original="$original $(shquote "$arg")"; done

# The default config follows the mode, since each stage has its own; --config still wins.
case "$job" in
    pretrain) CONFIG=configs/train/pretrain.yaml ;;
    finetune) CONFIG=configs/train/finetune.yaml ;;
    *)        CONFIG=configs/train/default.yaml ;;
esac
name="" queue="" wall="" cores="" mem="" dry="" sync=1
exports=$(mktemp)
trap 'rm -f "$exports"' EXIT

add_export() { printf 'export %s=%s\n' "$1" "$(shquote "$2")" >> "$exports"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --config)        need "$@"; CONFIG=$2; shift 2 ;;
        --held-out-line) need "$@"; add_export HELD_OUT_LINE "$2"; shift 2 ;;
        --pretrained)
            need "$@"
            [ "$job" = finetune ] || { echo "--pretrained only applies to the finetune mode" >&2; exit 2; }
            add_export PRETRAINED "$2"; shift 2 ;;
        --set)
            need "$@"
            case "$2" in *=*) ;; *) echo "--set needs NAME=VALUE, got: $2" >&2; exit 2 ;; esac
            case "${2%%=*}" in
                ""|[0-9]*|*[!A-Za-z0-9_]*) echo "bad variable name: ${2%%=*}" >&2; exit 2 ;;
            esac
            add_export "${2%%=*}" "${2#*=}"; shift 2 ;;
        --name)    need "$@"; name=$2;  shift 2 ;;
        --queue)   need "$@"; queue=$2; shift 2 ;;
        --wall)    need "$@"; wall=$2;  shift 2 ;;
        --cores)   need "$@"; cores=$2; shift 2 ;;
        --mem)     need "$@"; mem=$2;   shift 2 ;;
        --no-sync) sync=""; shift ;;
        --dry-run) dry=1; shift ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
[ -f "$CONFIG" ] || { echo "no config: $CONFIG" >&2; exit 2; }

if ! on_cluster && [ -z "$dry" ]; then
    need_connection
    [ -z "$sync" ] || sh scripts/hpc/sync.sh
    remote="cd $GENEFLOW_WORK/code && GENEFLOW_WORK=$GENEFLOW_WORK GENEFLOW_ENV=$GENEFLOW_ENV"
    remote="$remote sh scripts/hpc/submit.sh$original"
    # A login shell, so that bsub is on PATH.
    exec $GENEFLOW_SSH "$GENEFLOW_HOST" "bash -lc $(shquote "$remote")"
fi

add_export CONFIG "$CONFIG"
add_export GENEFLOW_WORK "$GENEFLOW_WORK"
add_export GENEFLOW_ENV "$GENEFLOW_ENV"

# Settings go straight after the first `set -eu`, before anything reads them.
render() {
    awk -v f="$exports" '{ print } !done && /^set -eu/ {
        while ((getline line < f) > 0) print line; done = 1 } END { exit !done }' "$template"
}

# REFUSE A GPU QUEUE BEFORE THE JOB IS EVEN SUBMITTED. The in-script guard catches this on the
# exec host, which still costs a dispatch to a GPU node; catching it here costs nothing. A script
# that wants an accelerator says so with `# geneflow-queue: gpu`. --queue is the only way to
# override the #BSUB line, so it is the only path that needs the check.
case "$queue" in
    gpu*|*a100*|*v100*|*h100*|*a10*|*a40*|*l40*)
        if ! grep -q '^# geneflow-queue: gpu' "$template"; then
            echo "$template does not declare '# geneflow-queue: gpu', so --queue $queue would" >&2
            echo "hold an accelerator it never uses. Submit it to milan or hpc, or add the" >&2
            echo "declaration if the job really does open a CUDA context." >&2
            exit 2
        fi
        ;;
esac

set --
[ -z "$name" ]  || set -- "$@" -J "$name"
[ -z "$queue" ] || set -- "$@" -q "$queue"
[ -z "$wall" ]  || set -- "$@" -W "$wall"
[ -z "$cores" ] || set -- "$@" -n "$cores"
[ -z "$mem" ]   || set -- "$@" -R "rusage[mem=$mem]"

if [ -n "$dry" ]; then
    render || { echo "$template has no 'set -eu' line to put settings after" >&2; exit 1; }
    echo "# would run: bsub $* < (the script above)"
    exit 0
fi

# LSF does not create the directory of -o/-e.
mkdir -p logs/submitted
rendered="logs/submitted/$(date +%Y%m%d-%H%M%S)-$$.sh"
render > "$rendered" || { echo "$template has no 'set -eu' line to put settings after" >&2; exit 1; }
echo "script: $PWD/$rendered"
bsub "$@" < "$rendered"
