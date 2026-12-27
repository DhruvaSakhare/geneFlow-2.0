#!/bin/bash
### SLURM variant of scripts/train.sh, for clusters that use sbatch instead of LSF.
###
### Single-stage training. The two-stage regime is LSF-only so far: see scripts/hpc/pretrain.sh
### and scripts/hpc/finetune.sh, and `geneflow pretrain` / `geneflow finetune` to run the stages
### directly under sbatch.
###
###   submit:  sbatch scripts/train_slurm.sh
###   status:  squeue -u $USER
###   kill:    scancel <jobid>

#SBATCH --job-name=geneflow2-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

set -euo pipefail

GENEFLOW_ENV="${GENEFLOW_ENV:-$HOME/geneflow2/venv}"
GENEFLOW_WORK="${GENEFLOW_WORK:-$HOME/geneflow2}"
HELD_OUT_LINE="${HELD_OUT_LINE:-HepG2}"

source "$GENEFLOW_ENV/bin/activate"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs "$GENEFLOW_WORK/checkpoints"

echo "Job:      ${SLURM_JOB_ID:-local}"
echo "Node:     $(hostname)"
echo "Held out: $HELD_OUT_LINE"
echo "Start:    $(date)"
nvidia-smi || true

geneflow train \
    --config configs/train/default.yaml \
    --held-out-line "$HELD_OUT_LINE" \
    --checkpoint-dir "$GENEFLOW_WORK/checkpoints/$HELD_OUT_LINE"

echo "End: $(date)"
