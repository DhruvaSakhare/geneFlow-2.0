#!/bin/sh
### Stage two: fine-tune on KOLF2.1J over a subset of its perturbations, on one A100.
###
###   submit:  sh scripts/hpc/submit.sh finetune \
###                --pretrained $GENEFLOW_WORK/checkpoints/pretrain/HepG2/best.pt
###   resume:  sh scripts/hpc/submit.sh finetune --set RESUME=$GENEFLOW_WORK/checkpoints/finetune/last.pt
###
### Stage one must have finished: PRETRAINED points at its best.pt. Weights only — the optimizer,
### schedule and step counter start fresh, because the pretraining schedule has already decayed.
###
### Resources, assumed rather than measured (see scripts/hpc/pretrain.sh for the same caveat):
###
###   mem 32GB/core x 8 cores  Higher than stage one: the atlas is ~2.5M cells, read h5ad-backed.
###                            The latents themselves are 2.5M x 128 float32, about 1.3 GB, but
###                            the backed reads and the per-perturbation index are what need room.
###   W 24:00                  One cell line, a pretrained start and ~50 epochs: much shorter
###                            than stage one. Still well under the 72 h cap.

#BSUB -J geneflow2-finetune
#BSUB -q gpua100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 24:00
#BSUB -o logs/finetune_%J.out
#BSUB -e logs/finetune_%J.err
#BSUB -N

# geneflow-queue: gpu -- this job trains or encodes on an accelerator and needs one.

set -eu

# ---- environment -------------------------------------------------------------
GENEFLOW_ENV="${GENEFLOW_ENV:-/work3/$USER/geneflow2/venv}"
GENEFLOW_WORK="${GENEFLOW_WORK:-/work3/$USER/geneflow2}"
CONFIG="${CONFIG:-configs/train/finetune.yaml}"
CKPT_DIR="${CKPT_DIR:-$GENEFLOW_WORK/checkpoints/finetune}"
PRETRAINED="${PRETRAINED:-$GENEFLOW_WORK/checkpoints/pretrain/HepG2/best.pt}"
RESUME="${RESUME:-}"

. "$GENEFLOW_ENV/bin/activate"

cd "$LS_SUBCWD"
mkdir -p logs "$CKPT_DIR"

if [ -z "$RESUME" ] && [ ! -f "$PRETRAINED" ]; then
    echo "no pretrained checkpoint at $PRETRAINED; run stage one first, or pass --pretrained" >&2
    exit 1
fi

echo "Job:        ${LSB_JOBID:-local}"
echo "Node:       $(hostname)"
echo "Stage:      finetune (KOLF2.1J, z-scored against same-batch NTCs)"
echo "Pretrained: $PRETRAINED"
echo "Config:     $CONFIG"
echo "Checkpoints:$CKPT_DIR"
echo "Start:      $(date)"
nvidia-smi || true

# ---- run ---------------------------------------------------------------------
set -- --config "$CONFIG" --checkpoint-dir "$CKPT_DIR"
if [ -n "$RESUME" ]; then
    set -- "$@" --resume "$RESUME"
else
    set -- "$@" --pretrained "$PRETRAINED"
fi

geneflow finetune "$@"

echo "End: $(date)"
