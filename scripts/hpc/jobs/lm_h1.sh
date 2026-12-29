#!/bin/bash
#BSUB -J gf2-lm-h1
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 12:00
#BSUB -o logs/lm_h1_%J.out
#BSUB -e logs/lm_h1_%J.err
export LINE=h1
export EFFECTS=/work3/s225191/geneflow2/data/h1_full.npz
export HELD=/work3/s225191/geneflow2/data/h1_heldout_60.json
export FOLDS=5
export INNER=3
export GRID="0.01 1 100 10000"
export OUT=/work3/s225191/geneflow2/runs/lm_h1
exec bash /work3/s225191/geneflow2/code/scripts/hpc/jobs/layer_matrix.sh
