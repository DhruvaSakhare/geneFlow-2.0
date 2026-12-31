#!/bin/bash
#BSUB -J gf2-grid
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=6GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 6:00
#BSUB -o logs/grid_%J.out
#BSUB -e logs/grid_%J.err
#
# The layer grid: every knowledge layer and the useful combinations, three closed-form arms,
# all scored on the SAME gene set.
#
# Sizing is measured, not copied: the comparable job used 20.6 GB against the 256 GB a training
# template asked for. 8 x 6 GB leaves room without holding a node hostage.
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

echo "===== combinations ====="
$P scripts/combine_layers.py --layers string=$V/derived/string64.npz go=$D/go64.npz \
  --out $D/comb_string_go.npz
$P scripts/combine_layers.py --layers string=$V/derived/string64.npz depmap=$V/derived/depmap64.npz \
  --out $D/comb_string_depmap.npz
$P scripts/combine_layers.py --layers string=$V/derived/string64.npz esmc=$D/esmc64.npz \
  --out $D/comb_string_esmc.npz
$P scripts/combine_layers.py \
  --layers string=$V/derived/string64.npz depmap=$V/derived/depmap64.npz \
           esmc=$D/esmc64.npz go=$D/go64.npz \
  --out $D/comb_all.npz

# Every row on the 236 genes all four layers cover. Scoring each layer on its own coverage is
# what made DepMap look clearly better than STRING on the 303 and a tie on the 268 -- the
# fallback rows, not the features, carried that difference.
LAYERS="
string:$V/derived/string64.npz
depmap:$V/derived/depmap64.npz
esmc:$D/esmc64.npz
go:$D/go64.npz
string+go:$D/comb_string_go.npz
string+depmap:$D/comb_string_depmap.npz
string+esmc:$D/comb_string_esmc.npz
all-four:$D/comb_all.npz
"

for ENTRY in $LAYERS; do
  NAME="${ENTRY%%:*}"
  FEATURES="${ENTRY#*:}"
  echo ""
  echo "######## $NAME, the 236 every layer covers ########"
  $P scripts/run_baselines.py configs/data/two_stage.yaml --dataset kolf21j \
    --kinds mean_effect linear bilinear \
    --target-genes $D/layer_overlap_four.json \
    --gene-features "$FEATURES" \
    --hgnc $V/string/hgnc_complete_set.txt --fallback bias \
    --max-cells-per-group 50 --n-cells 100 \
    --out /work3/s225191/geneflow2/runs/grid_${NAME}.json
done
echo ""
echo "===== grid complete ====="
