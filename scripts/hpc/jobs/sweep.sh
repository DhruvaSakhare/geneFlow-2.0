#!/bin/bash
#BSUB -J gf2-sweep
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 4:00
#BSUB -o logs/sweep_%J.out
#BSUB -e logs/sweep_%J.err
#
# Checks 3 and 4 on the mean-effect floor: is the informed arm shrunk toward the mean by a penalty
# nobody tuned, and where does whatever gain it has actually live?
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

for KIND in bilinear linear; do
  echo ""
  echo "######## $KIND over STRING, penalty sweep ########"
  $P scripts/sweep_penalty.py configs/data/two_stage.yaml --dataset kolf21j \
    --kind $KIND \
    --gene-features $V/derived/string64.npz \
    --target-genes $D/layer_overlap_four.json \
    --out /work3/s225191/geneflow2/runs/sweep_${KIND}_string.json
done
