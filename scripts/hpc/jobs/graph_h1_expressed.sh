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

CODE=${GF_CODE:-/work3/s225191/geneflow2/code-graph-h1-expr}
if [ ! -d "$CODE" ]; then
  echo "MISSING $CODE. Snapshot the committed tree before submitting:"
  echo "  git archive <commit> | (mkdir -p $CODE && tar -x -C $CODE)"
  echo "Refusing the shared directory, which another thread's sync may have replaced."
  exit 1
fi
cd "$CODE"
export PYTHONPATH=$CODE:${PYTHONPATH:-}
P=/work3/s225191/geneflow2/venv/bin/python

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
DETECT=$D/h1_detection.npz
OUT=$R/graph_h1_expressed
mkdir -p "$OUT"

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
    --context vcc2025:H1 --max-control-cells 20000 --out "$DETECT"
fi

# ------------------------------------------------ node2vec, as a second frozen vector
# string64.npz has NO provenance file: the tree calls it node2vec over STRING v12 at combined 400
# and nothing beside the asset says so. A node2vec embedding of a graph whose channels, threshold,
# dimension and seed we chose is the control that makes the comparison interpretable -- if it
# behaves like string64 then the asset is what the tree claims and the channel difference is the
# whole story; if it does not, something else about that file matters. It is unsupervised, so the
# walks see the graph and nothing else and there is no leak surface.
N2V=$D/string_clean_n2v64.npz
N2VE=$D/string_clean_n2v64_expressed.npz
if [ -f "$N2V" ]; then echo "have $N2V"; else
  echo "===== node2vec on the clean graph ====="
  $P scripts/embed_node2vec.py --links "$LINKS" --info "$INFO" \
    --channels experimental database --min-score 700 --dim 64 --seed 0 --out "$N2V"
fi
if [ -f "$N2VE" ]; then echo "have $N2VE"; else
  echo "===== node2vec on the expressed-only clean graph ====="
  $P scripts/embed_node2vec.py --links "$LINKS" --info "$INFO" \
    --channels experimental database --min-score 700 --dim 64 --seed 0 \
    --expressed "$DETECT" --expressed-context vcc2025:H1 --min-detection 0.05 --out "$N2VE"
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

# ----------------------------------------- the frozen vectors beside each other
# One invocation so the panel is the intersection of all four layers and no arm is charged for a
# fallback the others did not pay. graph_neighbour comes along once as the parameter-free
# reference; it reads the graph, not any of these embeddings, and is labelled as such in the output.
echo "===== string64, spectral-clean, node2vec-clean and node2vec-expressed, one panel ====="
$P scripts/run_effects_fit.py "$EFFECTS" \
  --target-genes "$PANEL" \
  --layers string=$V/derived/string64.npz string_clean=$CLEAN \
           n2v_clean=$N2V n2v_expressed=$N2VE \
  --kinds mean_effect linear bilinear graph_neighbour \
  --common-panel-across-layers \
  --folds 5 --inner-folds 3 --ridge-grid 0.01 1 100 10000 \
  --arm-grid graph_neighbour=0.1,0.5,2,10 \
  $GRAPH \
  --out "$OUT/frozen_vectors.json"

echo "===== done ====="
