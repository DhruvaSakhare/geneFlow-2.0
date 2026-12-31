#!/bin/bash
#BSUB -J gf2-vcc
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 6:00
#BSUB -o logs/vcc_%J.out
#BSUB -e logs/vcc_%J.err
#
# The competition's own ten metrics, on our data and our splits. Unblocked by the counts-path
# check passing at Spearman 0.9659.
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
D=/work3/s225191/geneflow2/data
V=/work3/s225191/vcc/data

echo "######## vcc2026, STRING, the 236 every layer covers ########"
$P scripts/score_cell_eval.py configs/data/two_stage.yaml --dataset kolf21j \
  --kinds mean_effect control_mean additive linear bilinear nearest_neighbour \
  --gene-features $V/derived/string64.npz \
  --target-genes $D/layer_overlap_four.json \
  --out /work3/s225191/geneflow2/runs/vcc2026_string.json
