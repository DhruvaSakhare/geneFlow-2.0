#!/bin/bash
#BSUB -J gf2-panels
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 6:00
#BSUB -o logs/panels_%J.out
#BSUB -e logs/panels_%J.err
#
# Three gene panels, same arms, same metrics: highly variable as now, expressed-and-stable from
# control cells only, and no selection at all. Tests whether the panel choice moves the numbers as
# much as the information layers do, before more weight rests on the layer ranking.
set -e
export PYTHONUNBUFFERED=1
cd /work3/s225191/geneflow2/code
/work3/s225191/geneflow2/venv/bin/python scripts/compare_panels.py \
  configs/data/two_stage.yaml --dataset kolf21j \
  --gene-features /work3/s225191/vcc/data/derived/string64.npz \
  --target-genes /work3/s225191/geneflow2/data/layer_overlap_four.json \
  --kinds mean_effect linear bilinear \
  --out /work3/s225191/geneflow2/runs/panels_string.json
