#!/bin/bash
#BSUB -J gf2-grid7full
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 8:00
#BSUB -o logs/grid7full_%J.out
#BSUB -e logs/grid7full_%J.err
#
# The layer grid fitted ACROSS seven contexts. The five-context grid fitted on KOLF2.1J's own
# perturbations, so this is the first run where the knowledge-to-effect map sees X-Atlas's
# genome-wide gene set -- the test of whether "the layers carry almost nothing" is about the
# layers or about having only 2,598 distinct training genes.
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
# Unbuffered, so the per-layer tables appear in the log while the job runs.
export PYTHONUNBUFFERED=1
cd /work3/s225191/geneflow2/code
P=/work3/s225191/geneflow2/venv/bin/python
D=/work3/s225191/geneflow2/data
V=/work3/s225191/vcc/data

$P scripts/run_grid_multicontext.py configs/data/seven_context_full.yaml \
  --score-context kolf21j:KOLF2.1J \
  --target-genes $D/layer_overlap_four.json \
  --kinds mean_effect linear bilinear \
  --layers string=$V/derived/string64.npz depmap=$V/derived/depmap64.npz \
           esmc=$D/esmc64.npz go=$D/go64.npz \
           string+go=$D/comb_string_go.npz all-four=$D/comb_all.npz \
  --out /work3/s225191/geneflow2/runs/grid7_full.json
