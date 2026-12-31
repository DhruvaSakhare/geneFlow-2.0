#!/bin/bash
#BSUB -J gf2-pensens
#BSUB -q milan
#BSUB -n 4
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 12:00
#BSUB -o logs/pensens_%J.out
#BSUB -e logs/pensens_%J.err
#
# WHY THIS EXISTS, and it has to go in the write-up beside the big-line table.
#
# The penalty is chosen by cross-validation inside each fold's training rows, which is right but
# costs seven scoring passes per configuration per fold. On H1 (240 training rows) a pass is
# seconds. On KOLF2.1J, HCT116 and HEK293T a pass scores ~4,555 perturbations against 4,000 genes
# and takes 4.5 MINUTES, so the full matrix would need ~39 hours a line and would not finish.
#
# So those three lines are scored at a FIXED penalty of 1, and this job measures what that costs:
# the narrowest and the widest configuration, each at 0.01 / 1 / 100, five folds. With ~9,000
# training rows against at most 256 columns the ridge term should be nearly irrelevant, and if it
# is, a fixed penalty there is a stated simplification rather than an unfair comparison. If the
# scores DO move with the penalty, the big-line table has to be read with that written beside it.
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
P=/work3/s225191/geneflow2/venv/bin/python
D=/work3/s225191/geneflow2/data
V=/work3/s225191/vcc/data
R=/work3/s225191/geneflow2/runs
mkdir -p $R/pensens
for PEN in 0.01 1 100; do
  echo "===== KOLF2.1J at penalty $PEN ====="
  $P scripts/run_effects_fit.py $D/kolf_full_channel.npz \
    --target-genes $R/lm_kolf/panel.json \
    --layers string=$V/derived/string64.npz \
             string+depmap+go+esmc=$R/lm_kolf/layers/string_depmap_go_esmc.npz \
    --kinds mean_effect linear bilinear --folds 5 --seed 0 \
    --ridge-grid $PEN --out $R/pensens/kolf_$PEN.json
done
echo "===== done ====="
