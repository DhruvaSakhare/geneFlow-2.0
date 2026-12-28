#!/bin/bash
#BSUB -J gf2-ceilings
#BSUB -q milan
#BSUB -n 4
#BSUB -R "rusage[mem=24GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 6:00
#BSUB -o logs/ceilings_%J.out
#BSUB -e logs/ceilings_%J.err
#
# The split-half ceiling for each newly fitted line, on the SAME held-out list the fifteen
# configurations use. layer_matrix.sh does not compute it -- the split-half arm takes no layers, so
# it sits outside that loop -- and a table of arms with no ceiling beside them cannot be read: on
# KOLF2.1J every arm is inside noise of the floor and the ceiling is 0.015, which says the
# measurement resolves nothing, while the same arms on H1 sit against a ceiling of 0.70.
set -e
# `bsub < file` runs the job from a copy LSF makes, so $0 is not in jobs/ and the guard has
# to be found by CODE instead.
GUARD="${CODE:-/work3/s225191/geneflow2/code}/scripts/hpc/jobs/cpu_only.sh"
if [ -f "$GUARD" ]; then . "$GUARD"; else echo "cpu_only.sh not found at $GUARD" >&2; exit 4; fi
export PYTHONUNBUFFERED=1
CODE="${CODE:-/work3/s225191/geneflow2/code}"
cd "$CODE"
export PYTHONPATH="$CODE/src:$CODE:$PYTHONPATH"
P=/work3/s225191/geneflow2/venv/bin/python
CHECK="$CODE/scripts/hpc/jobs/import_check.sh"
if [ -f "$CHECK" ]; then . "$CHECK"; else echo "import_check.sh not found at $CHECK" >&2; exit 5; fi
D=/work3/s225191/geneflow2/data
V=/work3/s225191/vcc/data
LINES="${LINES:-k562ess rpe1 hepg2 jurkat}"

for L in $LINES; do
  E="$D/${L}_effects.npz"
  [ -f "$E" ] || { echo "no effects for $L yet, skipping"; continue; }
  if [ ! -f "$D/held_${L}_240.json" ]; then
    $P scripts/held_out_for_line.py "$E" \
      --layers string=$V/derived/string64.npz depmap=$V/derived/depmap64.npz \
        go=$D/go64.npz esmc=$D/esmc64.npz \
      --size 240 --out "$D/held_${L}_240.json"
  fi
  echo "########## $L ##########"
  # One arm and no layers: this is the measurement judging itself, so the layer files are
  # irrelevant to it and the only thing that must match the matrix run is the held-out list.
  $P scripts/run_effects_fit.py "$E" \
    --target-genes "$D/held_${L}_240.json" \
    --layers string=$V/derived/string64.npz \
    --kinds mean_effect --folds 5 --inner-folds 2 --seed 0 --split-half \
    --out "/work3/s225191/geneflow2/runs/ceiling_$L.json"
done
echo "===== done ====="
