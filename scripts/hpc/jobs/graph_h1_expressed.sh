#!/bin/bash
#BSUB -J gf2-graph-h1-expr
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=24GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 6:00
#BSUB -o logs/graph_h1_expr_%J.out
#BSUB -e logs/graph_h1_expr_%J.err
#
# DOES PRUNING THE GRAPH TO GENES H1 ACTUALLY EXPRESSES CHANGE WHAT THE GRAPH IS WORTH?
#
# Dhruva's point, 28 Dec: the clean STRING graph is 11,551 nodes whichever line is being fitted, so
# message passing and the neighbour average both reach genes H1 does not transcribe. An edge to a
# gene that is not expressed there cannot stand for a functional relationship in that line; it only
# dilutes the neighbourhood. Note what this does and does not change: a knocked-down gene is
# expressed by construction -- you cannot knock down what is not transcribed -- so the SCORED genes
# should nearly all survive and it is their NEIGHBOURS that are pruned. The job logs any scored gene
# that loses its node, because that would be a surprise worth seeing rather than absorbing.
#
# It changes neighbourhoods rather than only dropping isolated nodes, so the two-hop lookup is the
# arm most likely to move: at two hops a path can leave the expressed set and come back, and
# pruning closes those paths. If the margin GROWS, part of what the graph contributes was being
# diluted by edges to genes the line does not express.
#
# Degree normalisation is recomputed inside the pruned graph (GeneGraph.restrict_to), so a node's
# degree is its degree among expressed neighbours. Carrying the full-graph degrees over would
# divide an expressed neighbourhood by a count including neighbours no longer present, and the
# pruning would look harmful for a reason that is pure bookkeeping.
#
# Everything else is held fixed against the two runs already reported: same effects file, same
# panel, same five folds, same inner penalty selection, clean channels throughout. The unrestricted
# row is rerun here rather than quoted, so all three rows come off one invocation.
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

CODE=${GF_CODE:-/work3/s225191/geneflow2/code-graph-h1-expr}
if [ ! -d "$CODE" ]; then
  echo "MISSING $CODE. Snapshot the committed tree before submitting:"
  echo "  git archive <commit> | (mkdir -p $CODE && tar -x -C $CODE)"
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


for OPT in --graph-expressed --graph-min-detection --string-channels; do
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
# OVERRIDABLE, because the thresholds this job reads were regenerated. The first run of this
# comparison (31160530, 29 Dec) read `h1_detection.npz`, written from 10,000 of H1's 38,176 control
# cells, and its negative finding could not be reported until the thresholds came off the full
# control set. Both files are kept: DETECT names which one a run used and OUT keeps the two
# answers apart, so the pair can be compared rather than one quietly replacing the other.
DETECT=${DETECT:-$D/h1_detection.npz}
OUT=${OUT:-$R/graph_h1_expressed}
mkdir -p "$OUT"
echo "--- settings"
echo "DETECT=$DETECT"
echo "OUT=$OUT"

for F in "$EFFECTS" "$PANEL" "$LINKS" "$INFO" "$CLEAN"; do
  if [ ! -f "$F" ]; then echo "MISSING $F"; exit 1; fi
done

# ------------------------------------------- detection rates over H1's controls
# The H1 config lists all three files under ONE context against a single barcode ledger, so the
# 38,176 controls shared between them are read once rather than three times -- which is the same
# duplication that inflated H1's split-half ceiling.
if [ -f "$DETECT" ]; then
  echo "have $DETECT"
else
  echo "===== detection rate per gene over H1 control cells ====="
  $P scripts/expressed_genes.py --config configs/data/vcc2025_h1.yaml \
    --context vcc2025:H1 --max-control-cells "${MAX_CONTROL_CELLS:-20000}" \
    --require-min-cells "${REQUIRE_MIN_CELLS:-0}" --out "$DETECT"
fi

GRAPH="--string-links $LINKS --string-info $INFO --string-channels experimental database --string-min-score 700"
COMMON="--target-genes $PANEL --layers string_clean=$CLEAN --folds 5 --inner-folds 3 --ridge-grid 0.01 1 100 10000 --arm-grid graph_neighbour=0.1,0.5,2,10 --arm-grid graph_net=0"
GNN="--gnn-node-features embedding --gnn-out-dim 64 --gnn-hidden-dim 64 --gnn-layers 2 --gnn-dropout 0.1 --gnn-weight-decay 0.01 --gnn-max-epochs 400 --gnn-patience 40"

for HOPS in 1 2; do
  echo "===== UNRESTRICTED graph, lookup at $HOPS hop(s) ====="
  $P scripts/run_effects_fit.py "$EFFECTS" $COMMON \
    --kinds mean_effect bilinear graph_neighbour graph_net \
    $GRAPH $GNN --graph-hops $HOPS \
    --out "$OUT/full_${HOPS}hop.json"

  for DET in 0.05 0.10; do
    echo "===== EXPRESSED-ONLY graph at detection $DET, lookup at $HOPS hop(s) ====="
    $P scripts/run_effects_fit.py "$EFFECTS" $COMMON \
      --kinds mean_effect bilinear graph_neighbour graph_net \
      $GRAPH $GNN --graph-hops $HOPS \
      --graph-expressed "$DETECT" --graph-expressed-context vcc2025:H1 \
      --graph-min-detection $DET \
      --out "$OUT/expressed${DET}_${HOPS}hop.json"
  done
done

echo "===== done ====="
