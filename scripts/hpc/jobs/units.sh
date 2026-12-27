#!/bin/bash
#BSUB -J gf2-units
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 2:00
#BSUB -o logs/units_%J.out
#BSUB -e logs/units_%J.err
#
# The guard that has to pass before any cell-eval2 number is reported: the counts path and the
# log1p path must agree about which perturbations move the cell most.
set -e
cd /work3/s225191/geneflow2/code
/work3/s225191/geneflow2/venv/bin/python scripts/check_counts_path.py configs/data/two_stage.yaml \
  --dataset kolf21j --limit 200
