#!/bin/bash
#BSUB -J gf2-perline
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 6:00
#BSUB -o logs/perline_%J.out
#BSUB -e logs/perline_%J.err
#
# Did pooling across cell lines ever help? Three variants on the unfiltered seven contexts:
# the scored line alone, a balanced pool where donors cannot outvote it, and the pool as it stands.
set -e
export PYTHONUNBUFFERED=1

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
cd /work3/s225191/geneflow2/code
export PYTHONPATH=/work3/s225191/geneflow2/code:$PYTHONPATH
/work3/s225191/geneflow2/venv/bin/python scripts/run_perline_fit.py \
  configs/data/seven_context_full.yaml \
  --score-context kolf21j:KOLF2.1J \
  --gene-features /work3/s225191/vcc/data/derived/string64.npz \
  --target-genes /work3/s225191/geneflow2/data/layer_overlap_four.json \
  --kinds mean_effect linear bilinear \
  --out /work3/s225191/geneflow2/runs/perline_string.json
