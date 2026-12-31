#!/bin/bash
### One cell line's calibration measurement: DRF per metric, then every arm re-scored.
###
### One line per submission, deliberately. The four-line within-line run at a 250-cell cap was
### killed at 384 GB, because the loader holds every context in the config at once and the cost is
### cells x genes x contexts. A per-line config and a 4,000-gene panel bring that to a few GB, and
### the comparison does not need the lines in one process — nothing in this measurement crosses
### lines.
###
### Submitted with, e.g.:
###   bsub -J gf2-calib-h1 ... env LINE=... CONFIG=... < scripts/hpc/jobs/calibration.sh
### or through the per-line wrappers beside this file.
#BSUB -q milan
#BSUB -n 4
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 6:00
set -eu

ROOT=/work3/$USER/geneflow2
CODE=${CODE:-$ROOT/code-calib}
PANEL=${PANEL:-$ROOT/data/panel_4000.json}
CELLS=${CELLS:-400}
HELD=${HELD:-0.2}
MAXHELD=${MAXHELD:-150}
LAYERS=${LAYERS:-"string=/work3/s225191/vcc/data/derived/string64.npz depmap=/work3/s225191/vcc/data/derived/depmap64.npz"}
# Which arms to fit. The default is the three the first calibration runs used; the spread table
# wants the residual form too, since that is the only arm that has ever beaten the mean-effect
# floor and the question is whether beating it on the mean buys anything on the distribution.
KINDS=${KINDS:-"mean_effect linear bilinear"}
OUT=${OUT:-$ROOT/runs/calibration_${NAME}.json}

cd "$CODE"
mkdir -p "$(dirname "$OUT")" logs

# The shared venv has geneflow installed from the OTHER working tree, which the layer-matrix and
# GNN threads are using. Prepending this tree's src keeps the two from stepping on each other:
# this job runs this branch's code, and nothing is installed over theirs.
export PYTHONPATH="$CODE/src${PYTHONPATH:+:$PYTHONPATH}"

echo "=== calibration: $NAME ==="
echo "config=$CONFIG line=$LINE cells=$CELLS held=$HELD/$MAXHELD panel=$PANEL"
echo "commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

exec "$ROOT/venv/bin/python" scripts/run_calibration.py "$CONFIG" \
    --lines "$LINE" \
    --layers $LAYERS \
    --kinds $KINDS \
    --max-cells-per-group "$CELLS" \
    --held-out-fraction "$HELD" \
    --max-held-out "$MAXHELD" \
    --gene-space "$PANEL" \
    --chunk-size "${CHUNK:-10000}" \
    ${PERTS:+--perturbations "$PERTS"} \
    ${HOLD:+--held-out "$HOLD"} \
    ${DIST:+--distributional} \
    ${COVGENES:+--covariance-genes "$COVGENES"} \
    --seed "${SEED:-0}" \
    --out "$OUT"
