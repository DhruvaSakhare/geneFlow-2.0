#!/bin/bash
#BSUB -J gf2-h1depth
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=24GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 8:00
#BSUB -o logs/h1depth_%J.out
#BSUB -e logs/h1depth_%J.err
#
# THE DEPTH LADDER, on H1 rather than KOLF2.1J, and downward rather than upward.
#
# KOLF2.1J CANNOT be taken above 400 cells: 294 of its perturbations reach 400, 123 reach 450 and
# only 18 reach 600. The "tops out at 1,025" figure is ONE perturbation, not a usable set, so the
# upward ladder that was supposed to be the decisive depth test does not exist on that line.
#
# H1 can carry it, and in the more informative direction. H1 is the ONE line where the layers beat
# the floor, and the standing explanation is that it has 1,071 cells per effect against KOLF's 218.
# That is a falsifiable claim: subsample H1 down THROUGH KOLF's depth and the margin should
# disappear. If it survives at 200 cells, depth is not the explanation and something else about H1
# is -- which is a result either way, and it is the same line throughout, so dataset, batch count,
# gene set and perturbation count are all held fixed.
#
# Same 204 perturbations at every rung, named rather than derived: which genes can reach the top
# rung is exactly what varies with the cap.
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

for CAP in 100 200 400 800; do
  OUTF=$D/h1_depth$CAP.npz
  if [ -f "$OUTF" ]; then echo "have $OUTF"; else
    echo "===== building rung $CAP ====="
    $P scripts/build_effects.py \
      $V/vcc2025/train/adata_Training.h5ad \
      $V/vcc2025/validation/adata_Validation.h5ad \
      $V/vcc2025/test/adata_Test.h5ad \
      --panel $D/panel_4000.json --var-key _index --target-col target_gene \
      --batch-col batch --control-label non-targeting --row-block 20000 \
      --targets $D/h1_deep800.json --max-cells-per-target $CAP --halves \
      --out "$OUTF"
  fi
done

for CAP in 100 200 400 800; do
  echo "===== scoring rung $CAP ====="
  $P scripts/layer_matrix.py $D/h1_depth$CAP.npz \
    --target-genes $D/h1_deep_heldout50.json \
    --layer string=$V/derived/string64.npz \
    --layer depmap=$V/derived/depmap64.npz \
    --layer go=$D/go64.npz \
    --layer esmc=$D/esmc64.npz \
    --max-size 2 --folds 5 --inner-folds 2 --ridge-grid 0.01 1 100 \
    --out-dir /work3/s225191/geneflow2/runs/h1_depth$CAP
done
echo "===== done ====="
