#!/bin/bash
#BSUB -J gf2-oracle
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=24GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 4:00
#BSUB -o logs/oracle_%J.out
#BSUB -e logs/oracle_%J.err
#
# Calibrate the metric scale: constant floor, oracle, oracle plus noise at four levels, and the
# split-half reproducibility of the measurement itself. No fitting -- pure scoring.
set -e
export PYTHONUNBUFFERED=1
cd /work3/s225191/geneflow2/code
export PYTHONPATH=/work3/s225191/geneflow2/code:$PYTHONPATH
/work3/s225191/geneflow2/venv/bin/python scripts/run_oracle_scale.py \
  configs/data/seven_context.yaml \
  --score-context kolf21j:KOLF2.1J \
  --target-genes /work3/s225191/geneflow2/data/layer_overlap_four.json \
  --noise-levels 0.1 0.25 0.5 1.0 \
  --out /work3/s225191/geneflow2/runs/oracle_scale.json
