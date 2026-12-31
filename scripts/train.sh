#!/bin/sh
### DTU GBAR / LSF submission template for geneFlow 2.0 training on a single A100.
###
### Single-stage training. For the two-stage regime (pretrain on the seven public lines, then
### fine-tune on KOLF2.1J over a subset of its perturbations) use scripts/hpc/pretrain.sh and
### scripts/hpc/finetune.sh instead:
###
###   sh scripts/hpc/submit.sh pretrain --held-out-line HepG2
###   sh scripts/hpc/submit.sh finetune --pretrained .../checkpoints/pretrain/HepG2/best.pt
###
###   submit:  sh scripts/hpc/submit.sh train --held-out-line K562
###   status:  bstat -u $USER      or   bjobs
###   kill:    bkill <jobid>
###
### Plain `bsub < scripts/train.sh` also works, from the code directory on a login node, and
### uses the defaults below.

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

# geneflow-queue: gpu -- this job trains or encodes on an accelerator and needs one.

set -eu

# ---- environment -------------------------------------------------------------
# PyTorch cu126 wheels ship their own CUDA libraries, so no CUDA module is needed.
GENEFLOW_ENV="${GENEFLOW_ENV:-/work3/$USER/geneflow2/venv}"
GENEFLOW_WORK="${GENEFLOW_WORK:-/work3/$USER/geneflow2}"
HELD_OUT_LINE="${HELD_OUT_LINE:-HepG2}"
CONFIG="${CONFIG:-configs/train/default.yaml}"

. "$GENEFLOW_ENV/bin/activate"

cd "$LS_SUBCWD"
mkdir -p logs "$GENEFLOW_WORK/checkpoints"

echo "Job:        ${LSB_JOBID:-local}"
echo "Node:       $(hostname)"
echo "Held out:   $HELD_OUT_LINE"
echo "Start:      $(date)"
nvidia-smi || true

# ---- run ---------------------------------------------------------------------
geneflow train \
    --config "$CONFIG" \
    --held-out-line "$HELD_OUT_LINE" \
    --checkpoint-dir "$GENEFLOW_WORK/checkpoints/$HELD_OUT_LINE"

echo "End: $(date)"
