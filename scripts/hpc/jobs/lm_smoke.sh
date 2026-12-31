#!/bin/bash
#BSUB -J gf2-lm-smoke
#BSUB -q milan
#BSUB -n 4
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 1:00
#BSUB -o logs/lmsmoke_%J.out
#BSUB -e logs/lmsmoke_%J.err
export LINE=h1smoke
export EFFECTS=/work3/s225191/geneflow2/data/h1_full.npz
export HELD=/work3/s225191/geneflow2/data/h1_heldout_60.json
export FOLDS=1
export INNER=2
export GRID="1 100"
export OUT=/work3/s225191/geneflow2/runs/lm_smoke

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
exec bash /work3/s225191/geneflow2/code/scripts/hpc/jobs/layer_matrix.sh
