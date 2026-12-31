#!/bin/sh
### A tiny end-to-end run over the real files, as the gate before any scored submission.
###
###   sh scripts/hpc/submit.sh preflight
###
### Run this before submitting anything whose numbers you intend to read. It trains both stages on
### a few cells a group from the real /work3 files and asserts the three things that produced
### wrong-but-plausible numbers on 2026-12-27: that both stages load the same datasets in the same
### units, that the scored split is the named held-out set rather than whatever the default split
### drew, and that the conditioning tokens alive at scoring time are the ones the config declares,
### with the fine-tune's own context covered.
###
### It is CPU-only and small on purpose: the point is to exercise the real loaders, the real
### configs and the real checkpoint round trip, not to produce a score. It prints no metric worth
### reading and it fails loudly rather than reporting.
#BSUB -J gf2-preflight
#BSUB -q hpc
#BSUB -n 4
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 1:00
#BSUB -o logs/preflight_%J.out
#BSUB -e logs/preflight_%J.err

set -e

# REFUSE A GPU QUEUE. Nothing in this job opens a CUDA context, so holding an accelerator here
# denies it to someone who needs one. A job of this project sat on a V100 for 59 minutes running
# closed-form fits on 27 Dec and drew DTU support ticket #43595, so the queue is checked here
# rather than trusted to the #BSUB line above: a resubmission with `bsub -q gpuv100 <` would
# otherwise silently occupy a GPU it never touches. A script that DOES want one declares
# `# geneflow-queue: gpu` in place of this block, and tests/test_queue_guard.py asserts that every
# script carrying a #BSUB header does one or the other.
case "${LSB_QUEUE:-}" in
  gpu*|*a100*|*v100*|*h100*|*a10*|*a40*|*l40*)
    echo "$LSB_QUEUE is a GPU queue and nothing in this job uses a GPU. Submit it to a CPU queue"
    echo "(milan, hpc) instead of holding an accelerator idle."
    exit 1
    ;;
esac

GENEFLOW_ENV="${GENEFLOW_ENV:-/work3/$USER/geneflow2/venv}"
GENEFLOW_WORK="${GENEFLOW_WORK:-/work3/$USER/geneflow2}"
PRETRAIN_CONFIG="${PRETRAIN_CONFIG:-configs/train/pretrain_real.yaml}"
FINETUNE_CONFIG="${FINETUNE_CONFIG:-configs/train/finetune_real.yaml}"
HELD_OUT_LINE="${HELD_OUT_LINE:-RPE1}"
CONTEXT="${CONTEXT:-KOLF2.1J}"
CELLS="${CELLS:-20}"

export PATH="$GENEFLOW_ENV/bin:$PATH"
cd "${GENEFLOW_CODE:-$GENEFLOW_WORK/code}"

echo "Preflight: $PRETRAIN_CONFIG -> $FINETUNE_CONFIG, context $CONTEXT, $CELLS cells a group"

python scripts/preflight.py \
    --pretrain "$PRETRAIN_CONFIG" \
    --finetune "$FINETUNE_CONFIG" \
    --held-out-line "$HELD_OUT_LINE" \
    --context "$CONTEXT" \
    --cells "$CELLS"
