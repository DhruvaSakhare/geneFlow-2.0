#!/bin/bash
#BSUB -J gf2-figures
#BSUB -q milan
#BSUB -n 4
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 4:00
#BSUB -o logs/figures_%J.out
#BSUB -e logs/figures_%J.err
#
# Reduce lines to the small files scripts/figures/plot_datasets.py draws from. LINES is a
# space-separated list of keys from scripts/figures/lines.py; "effects" does the effect sizes.
set -e
CODE="${CODE:-/work3/s225191/geneflow2/code}"
. "$CODE/scripts/hpc/jobs/cpu_only.sh"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=4
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba-$LSB_JOBID"
cd "$CODE"
export PYTHONPATH="$CODE/src:$CODE:$PYTHONPATH"
P=/work3/s225191/geneflow2/venv/bin/python
. "$CODE/scripts/hpc/jobs/import_check.sh"
OUT="${OUT:-/work3/s225191/geneflow2/figures}"
for line in ${LINES:?set LINES}; do
  if [ "$line" = effects ]; then
    $P scripts/figures/describe_effects.py --effects /work3/s225191/geneflow2/data --out "$OUT"
  else
    $P scripts/figures/describe_line.py "$line" --raw /work3/s225191/vcc/data \
      --effects /work3/s225191/geneflow2/data --out "$OUT" $EXTRA
  fi
done
