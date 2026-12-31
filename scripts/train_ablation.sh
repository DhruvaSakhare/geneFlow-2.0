#!/bin/sh
### One run of the ablation sweep. Submitted by scripts/ablate.sh, not by hand.
###
### RUN_ID, HELD_OUT_LINE, RUN_SEED and RUN_LAYERS are written in by scripts/hpc/submit.sh, so
### every run in the sweep uses the same config, the same splits and the same per-fold seed —
### which is what makes a difference between two runs attributable to the layer.

#BSUB -q gpua100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 8
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 24:00
#BSUB -o logs/ablation_%J.out
#BSUB -e logs/ablation_%J.err

# geneflow-queue: gpu -- this job trains or encodes on an accelerator and needs one.

set -eu

GENEFLOW_ENV="${GENEFLOW_ENV:-/work3/$USER/geneflow2/venv}"
GENEFLOW_WORK="${GENEFLOW_WORK:-/work3/$USER/geneflow2}"
CONFIG="${CONFIG:-configs/train/default.yaml}"

: "${RUN_ID:?set by scripts/ablate.sh}"
: "${HELD_OUT_LINE:?set by scripts/ablate.sh}"
: "${RUN_SEED:?set by scripts/ablate.sh}"

. "$GENEFLOW_ENV/bin/activate"

cd "$LS_SUBCWD"
mkdir -p logs "$GENEFLOW_WORK/ablation/$RUN_ID"

echo "Job:      ${LSB_JOBID:-local}"
echo "Run:      $RUN_ID"
echo "Held out: $HELD_OUT_LINE"
echo "Seed:     $RUN_SEED"
echo "Layers:   ${RUN_LAYERS:-<none>}"
echo "Start:    $(date)"

# shellcheck disable=SC2086  # RUN_LAYERS is a deliberate word list
# --seed belongs to geneflow itself, so it goes before the subcommand.
geneflow --seed "$RUN_SEED" train \
    --config "$CONFIG" \
    --held-out-line "$HELD_OUT_LINE" \
    --layers ${RUN_LAYERS:-} \
    --checkpoint-dir "$GENEFLOW_WORK/ablation/$RUN_ID"

echo "End: $(date)"
