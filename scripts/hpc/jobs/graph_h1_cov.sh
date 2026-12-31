#!/bin/bash
#BSUB -J gf2-graph-h1-cov
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 4:00
#BSUB -o logs/graph_h1_cov_%J.out
#BSUB -e logs/graph_h1_cov_%J.err
#
# HOW MUCH OF STRING'S MARGIN ON H1 IS THE BENCHMARK READ BACK TO US?
#
# The main run put combined-channel bilinear at 0.2643 +/- 0.0032 and the same arm over a
# clean-channel (experimental+database, >= 700) embedding at 0.2459 +/- 0.0026: +0.0184, about six
# fold spreads. That would be the price of the text-mining and co-expression channels -- EXCEPT
# the two layers were not asked the same question. string64 covers 58 of the 58 held-out genes and
# the clean embedding covers 50, because restricting the channels drops NODES as well as edges
# (18,246 -> 11,551). The eight uncovered genes fall back to the bias, so the deficit mixes "these
# channels carry information" with "this layer was scored partly on its fallback".
#
# This run fixes the panel to the genes BOTH cover and scores both there, which is the same
# coverage rule the layer matrix applies to combinations. Everything else is identical to the main
# run -- same effects file, same five folds, same inner penalty selection -- so the two tables
# differ in the panel alone and the difference between their margins IS the coverage component.
#
# graph_neighbour comes along at both hop counts because it reads the graph directly rather than an
# embedding of it, so it is the arm least affected by the node loss and the one whose two-hop
# figure tied clean bilinear.
set -eu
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

CODE=${GF_CODE:-/work3/s225191/geneflow2/code-graph-h1-cov}
if [ ! -d "$CODE" ]; then
  echo "MISSING $CODE. Snapshot the synced tree before submitting:"
  echo "  rm -rf $CODE && cp -a /work3/s225191/geneflow2/code $CODE"
  echo "Refusing the shared directory, which another thread's sync may have replaced."
  exit 1
fi
cd "$CODE"
# THE LIBRARY MUST COME FROM THE SNAPSHOT TOO. `scripts/` is run by path, so it always comes from
# $CODE, but `import geneflow` does not: the venv carries an editable install pinned to
# /work3/s225191/geneflow2/code/src, so until $CODE/src precedes it on PYTHONPATH every
# `import geneflow.*` silently resolves to the SHARED tree at whatever state another thread's sync
# left it. That is how 31159896 died on a `restrict_to` that existed in its own commit, and it means
# a run can be attributed to a commit whose library it never executed. PYTHONPATH precedes .pth
# entries in sys.path, so $CODE/src first is what makes the snapshot authoritative.
export PYTHONPATH=$CODE/src:$CODE:${PYTHONPATH:-}
P=/work3/s225191/geneflow2/venv/bin/python

# Which library did we actually get? Printed before any work, and fatal when it is the wrong tree:
# a run that imports another tree's geneflow produces numbers no commit accounts for, so it must
# fail here rather than in the middle, or quietly succeed against code nobody reviewed.
echo "--- library provenance"
$P -c "import geneflow, geneflow.conditioning.graph as g; print(geneflow.__file__); print(hasattr(g.GeneGraph, 'restrict_to'))"
GENEFLOW_FILE=$($P -c "import geneflow; print(geneflow.__file__)")
case "$GENEFLOW_FILE" in
  "$CODE"/*) ;;
  *)
    echo "geneflow resolves to $GENEFLOW_FILE, which is NOT under $CODE."
    echo "The venv's editable install (code/src) is winning over the snapshot. Refusing to run:"
    echo "the results would belong to whatever that tree currently holds, not to this commit."
    exit 1
    ;;
esac


for OPT in --common-panel-across-layers --string-channels --arm-grid; do
  if ! $P scripts/run_effects_fit.py --help 2>&1 | grep -q -- "$OPT"; then
    echo "$CODE/scripts/run_effects_fit.py has no $OPT — not the branch this job needs."
    exit 1
  fi
done

D=/work3/s225191/geneflow2/data
V=/work3/s225191/vcc/data
R=/work3/s225191/geneflow2/runs

EFFECTS=$D/h1_full.npz
PANEL=${PANEL:-$R/lm_h1/panel.json}
LINKS=${LINKS:-$V/string/9606.protein.links.detailed.v12.0.txt.gz}
INFO=${INFO:-$V/string/9606.protein.info.v12.0.txt.gz}
CLEAN=$D/string_clean64.npz
OUT=$R/graph_h1_cov
mkdir -p "$OUT"

for F in "$EFFECTS" "$PANEL" "$LINKS" "$INFO" "$CLEAN"; do
  if [ ! -f "$F" ]; then echo "MISSING $F"; exit 1; fi
done

echo "===== both frozen arms on the genes BOTH layers cover ====="
$P scripts/run_effects_fit.py "$EFFECTS" \
  --target-genes "$PANEL" \
  --layers string=$V/derived/string64.npz string_clean=$CLEAN \
  --kinds mean_effect linear bilinear graph_neighbour \
  --common-panel-across-layers \
  --folds 5 --inner-folds 3 \
  --ridge-grid 0.01 1 100 10000 \
  --arm-grid graph_neighbour=0.1,0.5,2,10 \
  --string-links "$LINKS" --string-info "$INFO" \
  --string-channels experimental database --string-min-score 700 \
  --out "$OUT/onehop.json"

echo "===== the same, with the lookup at two hops ====="
$P scripts/run_effects_fit.py "$EFFECTS" \
  --target-genes "$PANEL" \
  --layers string=$V/derived/string64.npz string_clean=$CLEAN \
  --kinds mean_effect bilinear graph_neighbour \
  --common-panel-across-layers \
  --folds 5 --inner-folds 3 \
  --ridge-grid 0.01 1 100 10000 \
  --arm-grid graph_neighbour=0.1,0.5,2,10 \
  --string-links "$LINKS" --string-info "$INFO" \
  --string-channels experimental database --string-min-score 700 --graph-hops 2 \
  --out "$OUT/twohop.json"

echo "===== the ceiling on the narrowed panel ====="
$P scripts/run_effects_fit.py "$EFFECTS" \
  --target-genes "$PANEL" --layers string=$V/derived/string64.npz string_clean=$CLEAN \
  --common-panel-across-layers --split-half \
  --out "$OUT/split_half.json" || echo "no halves; margins unanchored"

echo "===== done ====="
