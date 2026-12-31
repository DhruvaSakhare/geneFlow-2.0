#!/bin/sh
### Stage one of the two-stage regime: pretrain on the seven public CRISPRi lines, on one A100.
###
###   submit:  sh scripts/hpc/submit.sh pretrain --held-out-line HepG2
###   resume:  sh scripts/hpc/submit.sh pretrain --set RESUME=$GENEFLOW_WORK/checkpoints/pretrain/HepG2/last.pt
###   status:  bstat -u $USER      or   bjobs
###   kill:    bkill <jobid>
###
### Resource requests are a considered guess, not a measurement. The only job that has run on
### gpua100 so far is `submit.sh check`, which used 257 MB of the 8 GB it asked for — it imports
### torch and exits, so it says nothing about a training run. What is assumed here:
###
###   mem 24GB/core x 8 cores  Latents are read from the cache, not encoded in the loop. A 128-d
###                            PCA latent over the seven lines is a few GB; the headroom is for
###                            the h5ad-backed reads and the dataloader workers.
###   n 8                      Eight dataloader workers, matching train.num_workers.
###   W 48:00                  Under the 72 h gpua100 cap, with room to resume once. Checkpoints
###                            land every epoch and every train.checkpoint_every_steps steps, so
###                            a kill costs an epoch rather than the run.
###
### Re-tune these from `bacct -l <jobid>` after the first real run.

#BSUB -J geneflow2-pretrain
#BSUB -q gpua100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 8
#BSUB -R "rusage[mem=24GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 48:00
#BSUB -o logs/pretrain_%J.out
#BSUB -e logs/pretrain_%J.err
#BSUB -N

# geneflow-queue: gpu -- this job trains or encodes on an accelerator and needs one.

set -eu

# ---- environment -------------------------------------------------------------
# PyTorch cu126 wheels ship their own CUDA libraries, so no CUDA module is needed.
GENEFLOW_ENV="${GENEFLOW_ENV:-/work3/$USER/geneflow2/venv}"
GENEFLOW_WORK="${GENEFLOW_WORK:-/work3/$USER/geneflow2}"
HELD_OUT_LINE="${HELD_OUT_LINE:-HepG2}"
CONFIG="${CONFIG:-configs/train/pretrain.yaml}"
CKPT_DIR="${CKPT_DIR:-$GENEFLOW_WORK/checkpoints/pretrain/$HELD_OUT_LINE}"
RESUME="${RESUME:-}"

. "$GENEFLOW_ENV/bin/activate"

cd "$LS_SUBCWD"
mkdir -p logs "$CKPT_DIR"

echo "Job:        ${LSB_JOBID:-local}"
echo "Node:       $(hostname)"
echo "Stage:      pretrain (seven public CRISPRi lines, log1p counts)"
echo "Held out:   $HELD_OUT_LINE"
echo "Config:     $CONFIG"
echo "Checkpoints:$CKPT_DIR"
echo "Start:      $(date)"
nvidia-smi || true

# ---- run ---------------------------------------------------------------------
set -- --config "$CONFIG" --held-out-line "$HELD_OUT_LINE" --checkpoint-dir "$CKPT_DIR"
[ -z "$RESUME" ] || set -- "$@" --resume "$RESUME"

geneflow pretrain "$@"

echo "End: $(date)"
