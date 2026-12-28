#!/bin/bash
# One line's fifteen-configuration fit, for a line that has never had one: K562 essential, K562
# genome-wide, RPE1, HepG2, Jurkat. Set LINE and EFFECTS; submit with -J, -o and -e of your own.
#
# The held-out list is built here rather than reused. `layer_overlap_four.json` belongs to the
# KOLF/X-Atlas panel and shares no genes with these lines, and H1's list shares none with anything.
# It is the intersection of this line's perturbations that have BOTH halves with all four layers'
# coverage, sampled down to 240 -- the scale the other lines were scored at. The sample is about
# comparability, not runtime: delta Pearson over 1,500 held-out perturbations is not the same
# quantity as over 236, so leaving each line at its own count would put two different measurements
# in one column.
set -e
# `bsub < file` runs the job from a copy LSF makes, so $0 is not in jobs/ and the guard has
# to be found by CODE instead.
GUARD="${CODE:-/work3/s225191/geneflow2/code}/scripts/hpc/jobs/cpu_only.sh"
if [ -f "$GUARD" ]; then . "$GUARD"; else echo "cpu_only.sh not found at $GUARD" >&2; exit 4; fi
export PYTHONUNBUFFERED=1
: "${LINE:?set LINE}"
: "${EFFECTS:?set EFFECTS}"
CODE="${CODE:-/work3/s225191/geneflow2/code}"
cd "$CODE"
export PYTHONPATH="$CODE/src:$CODE:$PYTHONPATH"
P=/work3/s225191/geneflow2/venv/bin/python
CHECK="$CODE/scripts/hpc/jobs/import_check.sh"
if [ -f "$CHECK" ]; then . "$CHECK"; else echo "import_check.sh not found at $CHECK" >&2; exit 5; fi
D=/work3/s225191/geneflow2/data
V=/work3/s225191/vcc/data
OUT="${OUT:-/work3/s225191/geneflow2/runs/lm_$LINE}"
mkdir -p "$OUT"

if [ ! -f "$D/held_${LINE}_240.json" ]; then
  echo "===== $LINE: the held-out list ====="
  $P scripts/held_out_for_line.py "$EFFECTS" \
    --layers string=$V/derived/string64.npz depmap=$V/derived/depmap64.npz \
      go=$D/go64.npz esmc=$D/esmc64.npz \
    --size 240 --out "$D/held_${LINE}_240.json"
fi

export HELD="$D/held_${LINE}_240.json"
export FOLDS="${FOLDS:-5}"
export INNER="${INNER:-2}"
export GRID="${GRID:-0.01 1 100 10000}"
export INNER_MAX="${INNER_MAX:-400}"
export OUT
exec bash "$CODE/scripts/hpc/jobs/layer_matrix.sh"
