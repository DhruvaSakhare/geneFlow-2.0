#!/bin/sh
### DTU GBAR / LSF submission template for the one-off encoding pass: run the
### single-cell foundation model over every cell line and cache the latents.
###
###   submit:  bsub < scripts/encode.sh
###
### This is the expensive preprocessing step; training then reads the cached latents
### rather than re-running the foundation model every epoch.

#BSUB -J geneflow2-encode
#BSUB -q gpua100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 12:00
#BSUB -o logs/encode_%J.out
#BSUB -e logs/encode_%J.err
#BSUB -N

set -eu

GENEFLOW_ENV="${GENEFLOW_ENV:-/work3/$USER/miniforge3}"
DATA_ROOT="${DATA_ROOT:-data/perturb_seq}"
LATENT_ROOT="${LATENT_ROOT:-data/latents}"
LINES="${LINES:-K562 HEK293T HCT116 Jurkat RPE1 H1 HepG2}"

. "$GENEFLOW_ENV/bin/activate" geneflow2

cd "$LS_SUBCWD"
mkdir -p logs "$LATENT_ROOT"

echo "Job:   ${LSB_JOBID:-local}"
echo "Node:  $(hostname)"
echo "Start: $(date)"
nvidia-smi || true

for line in $LINES; do
    echo "encoding $line"
    geneflow encode \
        --config configs/train/default.yaml \
        --input "$DATA_ROOT/$line.h5ad" \
        --out "$LATENT_ROOT/$line.latents.npz"
done

echo "End: $(date)"
