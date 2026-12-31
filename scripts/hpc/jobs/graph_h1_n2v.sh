#!/bin/bash
#BSUB -J gf2-graph-h1-n2v
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 6:00
#BSUB -o logs/graph_h1_n2v_%J.out
#BSUB -e logs/graph_h1_n2v_%J.err
#
# NODE2VEC ON A GRAPH WE CONTROL, BESIDE string64 WHICH HAS NO PROVENANCE FILE.
#
# string64.npz is described in the tree as node2vec over STRING v12 at a combined score of 400, and
# nothing written next to the asset says so. So every comparison against it rests on a description
# that cannot be checked. A node2vec embedding of a graph whose channels, threshold, dimension, walk
# parameters and seed we chose ourselves is the control that makes it interpretable: if a vector we
# built from clean channels behaves like string64, the asset is what the tree claims and the channel
# difference is the whole story; if it does not, something else about that file matters.
#
# It is also the one knowledge layer with NO LEAK SURFACE: the walks see the graph and nothing else,
# no effect, no held-out gene, no split. That is what makes it safe to fit once and reuse per fold.
#
# NOT RUN THE SAME NIGHT AS THE PRUNING COMPARISON. Split out of graph_h1_expressed.sh on 28 Dec so
# that at most two of our jobs sit on the cluster at a time. CPU only -- the walks are numpy and the
# skip-gram is a small torch model; neither wants a GPU, and the queue guard below refuses one.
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

CODE=${GF_CODE:-/work3/s225191/geneflow2/code-graph-h1-n2v}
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


for OPT in --string-channels --arm-grid; do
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
# OVERRIDABLE for the same reason as in graph_h1_expressed.sh: the expressed-only node2vec
# embedding is built from these thresholds, so which detection file was read has to be a setting
# and has to be printed, not a path baked into the script.
DETECT=${DETECT:-$D/h1_detection.npz}
OUT=${OUT:-$R/graph_h1_n2v}
mkdir -p "$OUT"
echo "--- settings"
echo "DETECT=$DETECT"
echo "OUT=$OUT"

for F in "$EFFECTS" "$PANEL" "$LINKS" "$INFO" "$CLEAN" "$DETECT"; do
  if [ ! -f "$F" ]; then echo "MISSING $F"; exit 1; fi
done

# ------------------------------------------------ node2vec, as a second frozen vector
# string64.npz has NO provenance file: the tree calls it node2vec over STRING v12 at combined 400
# and nothing beside the asset says so. A node2vec embedding of a graph whose channels, threshold,
# dimension and seed we chose is the control that makes the comparison interpretable -- if it
# behaves like string64 then the asset is what the tree claims and the channel difference is the
# whole story; if it does not, something else about that file matters. It is unsupervised, so the
# walks see the graph and nothing else and there is no leak surface.
# THE EXPRESSED EMBEDDING IS DERIVED FROM $DETECT, SO ITS NAME HAS TO FOLLOW $DETECT. With a
# fixed name, a rerun on regenerated thresholds would find the file already there, print "have",
# and score the OLD vectors under the new run's label -- the cached-artefact version of the same
# mistake the detection cap was.
N2V=${N2V:-$D/string_clean_n2v64.npz}
N2VE=${N2VE:-$D/string_clean_n2v64_expressed_$(basename "$DETECT" .npz).npz}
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
