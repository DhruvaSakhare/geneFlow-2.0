#!/bin/bash
#BSUB -J gf2-units
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 4:00
#BSUB -o logs/units_%J.out
#BSUB -e logs/units_%J.err
#
# One normalisation per process, then compare the two files. Holding both populations live ran out
# of memory twice, at 48 GB and again at 256 GB: KOLF2.1J keeps 564,301 cells after the group cap
# and the loader caches, so an explicit free between them was not enough.
set -e
# Unbuffered, so progress and partial tables are visible in the log while the job runs rather
# than only when the process exits. A long job that prints nothing is indistinguishable from a
# hung one, and this session wasted several checks on that.
export PYTHONUNBUFFERED=1
cd /work3/s225191/geneflow2/code
P=/work3/s225191/geneflow2/venv/bin/python
R=/work3/s225191/geneflow2/runs

$P scripts/check_counts_path.py configs/data/two_stage.yaml --dataset kolf21j \
  --emit log1p --out $R/units_log1p.json
$P scripts/check_counts_path.py configs/data/two_stage.yaml --dataset kolf21j \
  --emit none --out $R/units_none.json
$P scripts/check_counts_path.py configs/data/two_stage.yaml --dataset kolf21j \
  --compare $R/units_log1p.json $R/units_none.json
