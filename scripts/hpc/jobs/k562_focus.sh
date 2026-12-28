#!/bin/bash
#BSUB -J gf2-k562focus
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=24GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 8:00
#BSUB -o logs/k562focus_%J.out
#BSUB -e logs/k562focus_%J.err
#
# One line, finished properly. K562 essential is the choice because it carries the largest STRING
# margin measured anywhere (+0.076 at ~38x the fold spread), 34-48 batches behind each effect so the
# within-batch differencing has real replication, per-cell depth between KOLF's and H1's, and a
# genome-wide sibling from the same lab and the same cells -- which is the comparison that settles
# whether the screen's gene set is what decides any of this.
#
# NOT the fifteen combinations. The evidence that combining does not help is already weak-negative,
# and the grid is what produced the fifteen-hour runs and the cluster load. Combinations come back
# only if a single layer shows something worth combining.
#
# STRING appears TWICE on purpose: the shipped combined-channel embedding and the clean one
# (experimental + database at >= 0.7). The combined channels include text-mining and co-expression,
# which read the benchmark back to us, and the GNN thread measured that at +0.019 on matched
# coverage -- about a third of STRING's margin over the floor. Reporting one without the other
# either overstates the layer or hides the leak.
set -e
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
R=/work3/s225191/geneflow2/runs
E="$D/k562ess_effects.npz"
HELD="$D/held_k562ess_240.json"
mkdir -p "$R"

[ -f "$E" ] || { echo "no effects at $E" >&2; exit 2; }
[ -f "$D/string_clean64.npz" ] || { echo "no clean-channel STRING at $D/string_clean64.npz" >&2; exit 2; }
if [ ! -f "$HELD" ]; then
  $P scripts/held_out_for_line.py "$E" \
    --layers string=$V/derived/string64.npz depmap=$V/derived/depmap64.npz \
      go=$D/go64.npz esmc=$D/esmc64.npz \
    --size 240 --out "$HELD"
fi

echo "===== the ceiling, between halves and at full depth ====="
$P scripts/run_effects_fit.py "$E" --target-genes "$HELD" \
  --layers string=$V/derived/string64.npz \
  --kinds mean_effect --folds 5 --inner-folds 2 --seed 0 --split-half \
  --out "$R/k562ess_ceiling.json"

echo "===== floor, linear and bilinear over STRING, both channel sets ====="
$P scripts/run_effects_fit.py "$E" --target-genes "$HELD" \
  --layers string=$V/derived/string64.npz string_clean=$D/string_clean64.npz \
  --kinds mean_effect linear bilinear --folds 5 --inner-folds 2 --seed 0 \
  --ridge-grid 0.01 1 100 10000 --inner-max-score 400 \
  --out "$R/k562ess_string.json"
echo "===== done ====="
