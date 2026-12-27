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
