#!/bin/sh
### DTU GBAR / LSF submission template for geneFlow 2.0 training on a single A100.
###
###   submit:  bsub < scripts/train.sh
###   status:  bstat -u $USER      or   bjobs
###   kill:    bkill <jobid>
###
### Override the held-out cell line per fold with:
###   bsub -J "geneflow-K562" -env "all, HELD_OUT_LINE=K562" < scripts/train.sh

#BSUB -J geneflow2-train
#BSUB -q gpua100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 8
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 24:00
#BSUB -o logs/train_%J.out
#BSUB -e logs/train_%J.err
#BSUB -N

set -eu

# ---- environment -------------------------------------------------------------
# PyTorch cu126 wheels ship their own CUDA libraries, so no CUDA module is needed.
GENEFLOW_ENV="${GENEFLOW_ENV:-/work3/$USER/miniforge3}"
GENEFLOW_WORK="${GENEFLOW_WORK:-/work3/$USER/geneflow2}"
HELD_OUT_LINE="${HELD_OUT_LINE:-HepG2}"

. "$GENEFLOW_ENV/bin/activate" geneflow2

cd "$LS_SUBCWD"
mkdir -p logs "$GENEFLOW_WORK/checkpoints"

echo "Job:        ${LSB_JOBID:-local}"
echo "Node:       $(hostname)"
echo "Held out:   $HELD_OUT_LINE"
echo "Start:      $(date)"
nvidia-smi || true

# ---- run ---------------------------------------------------------------------
geneflow train \
    --config configs/train/default.yaml \
    --held-out-line "$HELD_OUT_LINE" \
    --checkpoint-dir "$GENEFLOW_WORK/checkpoints/$HELD_OUT_LINE"

echo "End: $(date)"
