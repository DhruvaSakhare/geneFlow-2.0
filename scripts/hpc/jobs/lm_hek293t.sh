#!/bin/bash
#BSUB -J gf2-lm-hek293t
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=24GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 23:00
#BSUB -o logs/lm_hek293t_%J.out
#BSUB -e logs/lm_hek293t_%J.err
export LINE=hek293t
export EFFECTS=/work3/s225191/geneflow2/data/xatlas_HEK293T_full.npz
export HELD=/work3/s225191/geneflow2/data/layer_overlap_four.json
export FOLDS=5
export INNER=2
export GRID="1"
export OUT=/work3/s225191/geneflow2/runs/lm_hek293t
exec bash /work3/s225191/geneflow2/code/scripts/hpc/jobs/layer_matrix.sh
