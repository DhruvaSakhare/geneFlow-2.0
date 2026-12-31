#!/bin/bash
#BSUB -J gf2-lm-smoke
#BSUB -q milan
#BSUB -n 4
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 1:00
#BSUB -o logs/lmsmoke_%J.out
#BSUB -e logs/lmsmoke_%J.err
export LINE=h1smoke
export EFFECTS=/work3/s225191/geneflow2/data/h1_full.npz
export HELD=/work3/s225191/geneflow2/data/h1_heldout_60.json
export FOLDS=1
export INNER=2
export GRID="1 100"
export OUT=/work3/s225191/geneflow2/runs/lm_smoke
exec bash /work3/s225191/geneflow2/code/scripts/hpc/jobs/layer_matrix.sh
