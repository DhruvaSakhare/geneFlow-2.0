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
export PYTHONUNBUFFERED=1

# REFUSE A GPU QUEUE. Nothing in this job opens a CUDA context, so holding an accelerator here
# denies it to someone who needs one. A job of this project sat on a V100 for 59 minutes running
# closed-form fits on 27 Dec and drew DTU support ticket #43595, so the queue is checked here
# rather than trusted to the #BSUB line above: a resubmission with `bsub -q gpuv100 <` would
# otherwise silently occupy a GPU it never touches. A script that DOES want one declares
# `# geneflow-queue: gpu` in place of this block, and tests/test_queue_guard.py asserts that every
# script carrying a #BSUB header does one or the other.
case "${LSB_QUEUE:-}" in
  gpu*|*a100*|*v100*|*h100*|*a10*|*a40*|*l40*)
    echo "$LSB_QUEUE is a GPU queue and nothing in this job uses a GPU. Submit it to a CPU queue"
    echo "(milan, hpc) instead of holding an accelerator idle."
    exit 1
    ;;
esac
cd /work3/s225191/geneflow2/code
export PYTHONPATH=/work3/s225191/geneflow2/code:$PYTHONPATH
P=/work3/s225191/geneflow2/venv/bin/python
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

HELD="${HELD:-$D/layer_overlap_four.json}"
[ -f "$HELD" ] || { echo "held-out gene list missing: $HELD" >&2; exit 2; }

echo "===== matched width ($WIDTH), the primary table ====="
$P scripts/layer_matrix.py "$EFFECTS" \
  --target-genes "$HELD" \
  --layer string="$STRING" --layer depmap="$DEPMAP" \
  --layer go="$GO" --layer esmc="$ESMC" \
  --match-width "$WIDTH" --folds "$FOLDS" --inner-folds "$INNER" \
  --ridge-grid $GRID \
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
  --ridge-grid $GRID \
  --out-dir "$OUT/native"

echo "===== done: $OUT ====="
