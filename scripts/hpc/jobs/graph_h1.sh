#!/bin/bash
#BSUB -J gf2-graph-h1
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 8:00
#BSUB -o logs/graph_h1_%J.out
#BSUB -e logs/graph_h1_%J.err
#
# DOES A GRAPH OVER STRING BEAT A FROZEN EMBEDDING OF IT, on H1?
#
# STRING is the only knowledge layer on H1 that beats the mean-effect floor by more than its own
# fold spread: bilinear over string64 scores 0.2643 +/- 0.0032 against a floor of 0.2008 +/- 0.0016,
# and every other layer alone sits inside noise of the floor. So the graph is where the remaining
# question is, and it is asked on exactly the panel, folds and effects file the layer matrix used
# -- /work3/s225191/geneflow2/runs/lm_h1/panel.json, 58 genes, five folds, h1_full.npz -- so the
# numbers go in one table rather than two.
#
# TWO THINGS MAKE THIS RUN DIFFERENT FROM A PLAIN "TRAIN THE GNN".
#
# 1. CHANNELS. load_string_graph read STRING's COMBINED score, and string64.npz is documented as
#    STRING v12 at combined 400. Combined includes text-mining and co-expression; the literature
#    reports these screens and the public expression compendia contain them, so those channels can
#    read the benchmark back to us. Everything here uses experimental+database recombined by
#    STRING's own noisy-OR at >= 700, and a frozen embedding is REBUILT from that same clean graph
#    (scripts/embed_graph.py). Without that rebuild the comparison would be a clean graph against a
#    leaky embedding, which is unfair in the direction that would make the GNN look bad.
#    string64 is scored beside it anyway, so the size of the leak is visible instead of asserted.
#
# 2. CAPACITY. H1 has 240 training perturbations and ~192 in a fold. The GNN's head is the SAME
#    rank-10 bilinear head the frozen arm uses, zero-initialised so it starts at the floor rather
#    than at noise, and training stops on an inner validation split of the fold's TRAINING rows --
#    never the 58 scored genes. Parameter count and stopping epoch are logged per fit. The
#    graph_neighbour arm has no trained parameters at all and is the floor the GNN must beat
#    before message passing has earned anything.
#
# CPU on purpose: the graph is 18.5k nodes and a few hundred thousand edges, so an epoch is one
# sparse matmul and a GPU would spend longer queueing than computing. The layer-matrix thread is
# using the cluster too.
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

# RUN FROM A SNAPSHOT, NOT FROM THE SHARED SYNC DIRECTORY.
# sync.sh mirrors whatever is checked out on the Mac into /work3/.../code with --delete, and every
# thread resyncs before submitting. This job spent 23 minutes pending while another thread synced
# its own branch over the top, so the code that ran was not the code that was submitted: the CLI
# options this script passes had been replaced by a branch that does not have them. Take a copy at
# SUBMIT time (see the snapshot step below) and read from that, so queue time cannot change what
# runs.
CODE=${GF_CODE:-/work3/s225191/geneflow2/code-graph-h1}
if [ ! -d "$CODE" ]; then
  echo "MISSING $CODE. Snapshot the synced tree before submitting:"
  echo "  sh scripts/hpc/sync.sh && rm -rf $CODE && cp -a /work3/s225191/geneflow2/code $CODE"
  echo "Refusing to fall back to the shared directory, which another thread may have replaced."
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


# And prove the snapshot is the right code before spending a node on it. A wrong version here does
# not fail cleanly -- argparse rejects an unknown option with exit 2 after the job has already
# claimed its slot, and a version that merely lacks the graph ARMS would run and report a table
# with arms quietly missing.
for OPT in --arm-grid --string-channels --gnn-node-features; do
  if ! $P scripts/run_effects_fit.py --help 2>&1 | grep -q -- "$OPT"; then
    echo "$CODE/scripts/run_effects_fit.py has no $OPT — this is not the branch this job needs."
    echo "Re-sync from the branch carrying the graph arms and retake the snapshot."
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
OUT=$R/graph_h1
mkdir -p "$OUT"

for F in "$EFFECTS" "$PANEL" "$INFO"; do
  if [ ! -f "$F" ]; then echo "MISSING $F — this run must score the layer matrix's own panel and effects"; exit 1; fi
done

# No silent fallback to the plain links file. Falling back would put text-mining and co-expression
# back in without changing a single line of output, which is exactly the failure this guards.
if [ ! -f "$LINKS" ]; then
  echo "MISSING $LINKS"
  echo "Channel filtering needs STRING's protein.links.DETAILED file; the plain links file carries"
  echo "only the combined score. Fetch it with:"
  echo "  curl -sSLO https://stringdb-downloads.org/download/protein.links.detailed.v12.0/9606.protein.links.detailed.v12.0.txt.gz"
  echo "Refusing to run on the combined score instead."
  exit 1
fi

# ---------------------------------------------- the clean frozen embedding
if [ -f "$CLEAN" ]; then
  echo "have $CLEAN"
else
  echo "===== building a frozen embedding of the CLEAN graph ====="
  # --info explicitly: STRING ships no protein.info.detailed, so the name beside the links file
  # has to be given rather than derived from it.
  $P scripts/embed_graph.py --links "$LINKS" --info "$INFO" \
    --channels experimental database --min-score 700 --dim 64 --out "$CLEAN"
fi

GRAPH_ARGS="--string-links $LINKS --string-info $INFO --string-channels experimental database --string-min-score 700"

# ------------------------------------------------------------ the main table
# Both frozen layers in one invocation, so the panel, the folds and the inner selection are
# literally the same objects for every arm. bilinear over `string` reproducing 0.2643 is the check
# that the folds match the layer matrix's; if it does not reproduce, nothing else here is
# comparable to that table and the run should be thrown away.
echo "===== arms on the clean graph, against both frozen embeddings ====="
$P scripts/run_effects_fit.py "$EFFECTS" \
  --target-genes "$PANEL" \
  --layers string=$V/derived/string64.npz string_clean=$CLEAN \
  --kinds mean_effect linear bilinear graph_neighbour graph_net \
  --folds 5 --inner-folds 3 \
  --ridge-grid 0.01 1 100 10000 \
  --arm-grid graph_neighbour=0.1,0.5,2,10 \
  --arm-grid graph_net=0 \
  $GRAPH_ARGS \
  --gnn-node-features embedding --gnn-out-dim 64 --gnn-hidden-dim 64 --gnn-layers 2 \
  --gnn-dropout 0.1 --gnn-weight-decay 0.01 --gnn-max-epochs 400 --gnn-patience 40 \
  --out "$OUT/main.json"

# --------------------------------------------------- the graph-only variant
# node_features=learned: no knowledge vector anywhere, so the graph is the ONLY thing carrying
# information between genes and a held-out gene's row gets gradient solely through being a
# neighbour of training genes. The stronger claim and the easier one to overfit, which is why it
# is reported separately rather than mixed into the table above.
echo "===== the graph alone, with no frozen vector to start from ====="
$P scripts/run_effects_fit.py "$EFFECTS" \
  --target-genes "$PANEL" \
  --layers string_clean=$CLEAN \
  --kinds mean_effect graph_net \
  --folds 5 --inner-folds 3 --ridge-grid 1 --arm-grid graph_net=0 \
  $GRAPH_ARGS \
  --gnn-node-features learned --gnn-out-dim 64 --gnn-hidden-dim 64 --gnn-layers 2 \
  --gnn-dropout 0.1 --gnn-weight-decay 0.01 --gnn-max-epochs 400 --gnn-patience 40 \
  --out "$OUT/learned.json"

# ------------------------------------------------------------- two hops
# If two hops of a parameter-free lookup closes the gap on the GNN, then depth rather than learning
# is what the network was contributing, and that is worth knowing before anyone writes that message
# passing helped.
echo "===== the parameter-free lookup at two hops ====="
$P scripts/run_effects_fit.py "$EFFECTS" \
  --target-genes "$PANEL" \
  --layers string_clean=$CLEAN \
  --kinds mean_effect graph_neighbour \
  --folds 5 --inner-folds 3 --ridge-grid 1 \
  --arm-grid graph_neighbour=0.1,0.5,2,10 \
  $GRAPH_ARGS --graph-hops 2 \
  --out "$OUT/twohop.json"

# ------------------------------------------------------------- the ceiling
echo "===== split-half ceiling on this panel ====="
$P scripts/run_effects_fit.py "$EFFECTS" \
  --target-genes "$PANEL" --layers string_clean=$CLEAN --split-half \
  --out "$OUT/split_half.json" || echo "no halves in $EFFECTS; margins below are unanchored"

echo "===== done ====="
