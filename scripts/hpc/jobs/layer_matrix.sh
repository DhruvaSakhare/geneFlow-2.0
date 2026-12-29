#!/bin/bash
#BSUB -J gf2-layermatrix
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 8:00
#BSUB -o logs/layermatrix_%J.out
#BSUB -e logs/layermatrix_%J.err
#
# All four knowledge layers, alone and in every combination, on ONE cell line.
#
# Fifteen configurations: four singles, six pairs, four triples, the full set. Every one scored on
# the SAME panel -- the genes all four layers cover -- because a combined layer covers only the
# intersection of its parts, and scoring each configuration on its own coverage confounds "this
# combination is better" with "this combination was asked an easier question". The panel's cost in
# genes is printed.
#
# Each fold chooses its own penalty by cross-validation INSIDE its training perturbations. The
# penalty was fixed at 1 and never tuned, which was tolerable while every arm read a 64-wide layer
# and is not once they are concatenated.
#
# Submit one per line, e.g.
#   sh scripts/hpc/submit.sh scripts/hpc/jobs/layer_matrix.sh --set LINE=h1 --name lm-h1
#   sh scripts/hpc/submit.sh scripts/hpc/jobs/layer_matrix.sh --set LINE=kolf21j --name lm-kolf
# Override the effects file where the name is not discovered:
#   --set LINE=h1 --set EFFECTS=/work3/s225191/geneflow2/data/h1_effects_channel.npz
set -e
# `bsub < file` runs the job from a copy LSF makes, so $0 is not in jobs/ and the guard has
# to be found by CODE instead.
GUARD="${CODE:-/work3/s225191/geneflow2/code}/scripts/hpc/jobs/cpu_only.sh"
if [ -f "$GUARD" ]; then . "$GUARD"; else echo "cpu_only.sh not found at $GUARD" >&2; exit 4; fi
export PYTHONUNBUFFERED=1

# RUN FROM A SNAPSHOT, NOT FROM THE SHARED TREE.
#
# scripts/hpc/sync.sh mirrors a Mac checkout into /work3/.../code with --delete, and several
# threads re-sync before every submission. A job that PENDS for twenty minutes therefore starts
# against whatever tree landed last, not the one it was submitted with. This has already happened
# twice today: once as an argparse error, which is the harmless version, and once as two scripts
# silently reverting to an older copy.
#
# The dangerous version is neither of those. A reverted script missing an ARM rather than an
# option runs to completion and prints a table with that arm absent, which looks exactly like an
# arm that lost. So the snapshot is taken at SUBMIT time by the caller and passed in as CODE, and
# this job refuses to start if the snapshot does not carry what the run needs.
CODE="${CODE:-/work3/s225191/geneflow2/code}"
cd "$CODE"
# $CODE/src comes FIRST because geneflow is installed into the venv as an editable pointing at
# /work3/.../code/src. Without it a snapshot only overrides scripts/, and a change inside the
# package silently keeps running from the shared tree -- which is the failure this guard exists to
# stop, arriving by a different door.
export PYTHONPATH="$CODE/src:$CODE:$PYTHONPATH"
# Each option is checked in the FILE that has to carry it. Checking a list of files together
# passes as soon as any one of them matches, which hides exactly the case that bit today: one
# script reverted while its neighbour stayed current.
check_option () {
  if ! grep -q -e "$2" "$CODE/scripts/$1"; then
    echo "the snapshot at $CODE has a $1 with no $2; it is older than this job." >&2
    echo "Refusing to run, because a missing option can read as a result, not as an error." >&2
    exit 3
  fi
}
check_option run_effects_fit.py --inner-max-score
check_option run_effects_fit.py --ridge-grid
check_option layer_matrix.py --inner-max-score
check_option layer_matrix.py --common-panel
check_option combine_layers.py --equalise-blocks
for ARM in mean_effect linear bilinear; do
  if ! grep -q "\"$ARM\"" "$CODE/scripts/run_effects_fit.py"; then
    echo "the snapshot at $CODE does not mention the $ARM arm. Refusing to run: a table with" >&2
    echo "an arm silently absent looks exactly like an arm that lost." >&2
    exit 3
  fi
done
echo "running from snapshot $CODE"
P=/work3/s225191/geneflow2/venv/bin/python
CHECK="$CODE/scripts/hpc/jobs/import_check.sh"
if [ -f "$CHECK" ]; then . "$CHECK"; else echo "import_check.sh not found at $CHECK" >&2; exit 5; fi
D=/work3/s225191/geneflow2/data
V=/work3/s225191/vcc/data

LINE="${LINE:?set LINE, e.g. --set LINE=h1}"
FOLDS="${FOLDS:-5}"
INNER="${INNER:-3}"
WIDTH="${WIDTH:-64}"
GRID="${GRID:-0.01 1 100 10000}"
OUT="${OUT:-/work3/s225191/geneflow2/runs/layer_matrix_$LINE}"

# The effects file is discovered rather than assumed: the lines were built on different days by
# three different readers and do not share a naming convention. An ambiguous match stops with the
# listing instead of picking one, because picking the wrong one produces a plausible table.
if [ -z "${EFFECTS:-}" ]; then
  FOUND=$(ls -1 $D/*"$LINE"*effect*.npz $D/effects*"$LINE"*.npz 2>/dev/null | sort -u || true)
  COUNT=$(printf '%s\n' "$FOUND" | grep -c . || true)
  if [ "$COUNT" = "0" ]; then
    echo "no effects file for $LINE under $D. What is there:" >&2
    ls -la $D/*.npz >&2 || true
    exit 2
  fi
  if [ "$COUNT" != "1" ]; then
    echo "several effects files match $LINE; pass one with --set EFFECTS=..." >&2
    printf '%s\n' "$FOUND" >&2
    exit 2
  fi
  EFFECTS="$FOUND"
fi
echo "line $LINE, effects $EFFECTS"

# The four layers. A missing one stops the run: a table with a layer quietly absent looks exactly
# like a table in which that layer lost.
STRING="${STRING:-$V/derived/string64.npz}"
DEPMAP="${DEPMAP:-$V/derived/depmap64.npz}"
GO="${GO:-$D/go64.npz}"
ESMC="${ESMC:-$D/esmc64.npz}"
for f in "$STRING" "$DEPMAP" "$GO" "$ESMC"; do
  [ -f "$f" ] || { echo "layer file missing: $f" >&2; ls -la $D/*.npz $V/derived/*.npz >&2 || true; exit 2; }
done

# Capping the inner selection folds is what makes penalty tuning affordable on a line with
# thousands of perturbations: a selection pass costs time proportional to perturbations scored, and
# ranking four penalties needs far less precision than reporting a score. Reported scores always
# use the whole fold. 0 means no cap, which is right on a small line such as H1.
INNER_MAX="${INNER_MAX:-0}"
MAX_ARG=""
# An `[ ... ] && ...` here would return non-zero when the cap is off and `set -e` would end the job
# before it ran anything, so this is spelled as an if.
if [ "$INNER_MAX" -gt 0 ]; then
  MAX_ARG="--inner-max-score $INNER_MAX"
fi

HELD="${HELD:-$D/layer_overlap_four.json}"
[ -f "$HELD" ] || { echo "held-out gene list missing: $HELD" >&2; exit 2; }

echo "===== matched width ($WIDTH), the primary table ====="
$P scripts/layer_matrix.py "$EFFECTS" \
  --target-genes "$HELD" \
  --layer string="$STRING" --layer depmap="$DEPMAP" \
  --layer go="$GO" --layer esmc="$ESMC" \
  --match-width "$WIDTH" --folds "$FOLDS" --inner-folds "$INNER" \
  --ridge-grid $GRID $MAX_ARG \
  --out-dir "$OUT/matched"

# Native width second: where the two disagree the gap is the capacity effect, which is worth
# reporting rather than hiding. On synthetic data it was worth 0.49 of delta Pearson, so it is not
# a footnote.
echo "===== native width, the capacity check ====="
$P scripts/layer_matrix.py "$EFFECTS" \
  --target-genes "$HELD" \
  --layer string="$STRING" --layer depmap="$DEPMAP" \
  --layer go="$GO" --layer esmc="$ESMC" \
  --folds "$FOLDS" --inner-folds "$INNER" \
  --ridge-grid $GRID $MAX_ARG \
  --out-dir "$OUT/native"

echo "===== done: $OUT ====="
