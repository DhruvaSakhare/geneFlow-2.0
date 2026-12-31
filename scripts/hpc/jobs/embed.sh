#!/bin/bash
#BSUB -J gf2-embed
#BSUB -q hpc
#BSUB -n 8
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 24:00
#BSUB -o logs/embed_%J.out
#BSUB -e logs/embed_%J.err
#
# Embed EVERY cell of each line in LINES (space-separated keys from scripts/figures/lines.py).
# CPU only. Memory is per core, so -n 8 with 8GB is 64GB; the small lines need a fraction of it.
set -e
CODE="${CODE:-/work3/s225191/geneflow2/code}"
. "$CODE/scripts/hpc/jobs/cpu_only.sh"
THREADS="${LSB_DJOB_NUMPROC:-8}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
export NUMBA_NUM_THREADS=$THREADS
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba-$LSB_JOBID"
cd "$CODE"
export PYTHONPATH="$CODE/src:$CODE:$PYTHONPATH"
P=/work3/s225191/geneflow2/venv/bin/python
. "$CODE/scripts/hpc/jobs/import_check.sh"
OUT="${OUT:-/work3/s225191/geneflow2/figures}"
for line in ${LINES:?set LINES}; do
  $P scripts/figures/embed_all.py "$line" --raw /work3/s225191/vcc/data \
    --effects /work3/s225191/geneflow2/data --out "$OUT" $EXTRA
done
