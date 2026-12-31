#!/bin/bash
#BSUB -J gf2-papers
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=6GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 4:00
#BSUB -o logs/papers_%J.out
#BSUB -e logs/papers_%J.err
#
# Build the paper-derived conditioning layer for real. Until now the cache has held only
# manifest.yaml -- no backend has ever run, so this layer has been listed as ready on the strength
# of its plumbing rather than its contents.
#
# all-mpnet-base-v2 runs locally on CPU, so no text leaves the cluster.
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
export HF_HOME=/work3/s225191/geneflow2/.hf
export TOKENIZERS_PARALLELISM=false
P=/work3/s225191/geneflow2/venv/bin/python
D=/work3/s225191/geneflow2/data

$P scripts/embed_papers.py \
  --manifest $D/papers/manifest.yaml \
  --backend sentence_transformers \
  --model sentence-transformers/all-mpnet-base-v2 \
  --sections methods \
  --cache-dir $D/papers/cache \
  --dim 64

echo "===== cache contents ====="
ls -la $D/papers/cache | head -20
