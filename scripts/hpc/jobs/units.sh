#!/bin/bash
#BSUB -J gf2-units
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 4:00
#BSUB -o logs/units_%J.out
#BSUB -e logs/units_%J.err
#
# One normalisation per process, then compare the two files. Holding both populations live ran out
# of memory twice, at 48 GB and again at 256 GB: KOLF2.1J keeps 564,301 cells after the group cap
# and the loader caches, so an explicit free between them was not enough.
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
# Unbuffered, so progress and partial tables are visible in the log while the job runs rather
# than only when the process exits. A long job that prints nothing is indistinguishable from a
# hung one, and this session wasted several checks on that.
export PYTHONUNBUFFERED=1
cd /work3/s225191/geneflow2/code
P=/work3/s225191/geneflow2/venv/bin/python
R=/work3/s225191/geneflow2/runs

$P scripts/check_counts_path.py configs/data/two_stage.yaml --dataset kolf21j \
  --emit log1p --out $R/units_log1p.json
$P scripts/check_counts_path.py configs/data/two_stage.yaml --dataset kolf21j \
  --emit none --out $R/units_none.json
$P scripts/check_counts_path.py configs/data/two_stage.yaml --dataset kolf21j \
  --compare $R/units_log1p.json $R/units_none.json
