#!/bin/bash
#BSUB -J gf2-responsive
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=24GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 12:00
#BSUB -o logs/responsive_%J.out
#BSUB -e logs/responsive_%J.err
#
# Dhruva's question about the genome-wide lines: "for genome wide it can also be because we evaluate
# the wrong genes?" A genome-wide screen holds thousands of perturbations, most of which do nothing
# detectable, so a flat ceiling and a flat layer margin may be dilution by unresponsive targets
# rather than a line that cannot be measured.
#
# Three selection sources, because the answer depends entirely on how the stratum was chosen and the
# tempting choice is the leaky one:
#   line  magnitude in K562 essential, a different line. NO LEAK, and the honest number.
#   half  magnitude in half of this line's own cells. Partly leaks, weakly.
#   own   magnitude in the very effects being scored. LEAKS -- an upper bound on what the
#         stratification could possibly buy, reported as that and nothing else.
# If the responsive stratum resolves under `line`, "genome-wide does not resolve" becomes
# "genome-wide averages over genes that do nothing", which is a different and better claim. If only
# `own` resolves, the stratification bought nothing and the selection was the whole effect.
set -e
export PYTHONUNBUFFERED=1
CODE="${CODE:-/work3/s225191/geneflow2/code}"
cd "$CODE"
export PYTHONPATH="$CODE/src:$CODE:$PYTHONPATH"
P=/work3/s225191/geneflow2/venv/bin/python
D=/work3/s225191/geneflow2/data
V=/work3/s225191/vcc/data
R=/work3/s225191/geneflow2/runs
EFFECTS="${EFFECTS:-$D/kolf_full_channel.npz}"
HELD="${HELD:-$D/layer_overlap_four.json}"
LINE="${LINE:-kolf}"

for SRC in line half own; do
  EXTRA=""
  [ "$SRC" = line ] && EXTRA="--from-effects $D/k562ess_effects.npz"
  echo "########## selection source: $SRC ##########"
  if ! $P scripts/responsive_strata.py "$EFFECTS" --source "$SRC" $EXTRA \
      --targets "$HELD" --fraction 0.5 --out-prefix "$D/${LINE}_resp_$SRC"; then
    echo "stratification by $SRC did not produce strata; moving on"
    continue
  fi
  for STRAT in responsive unresponsive; do
    F="$D/${LINE}_resp_${SRC}_${STRAT}.json"
    [ -f "$F" ] || continue
    echo "===== $LINE | $SRC | $STRAT ====="
    # The ceiling and the arms on exactly the same stratum: a margin over the floor means nothing
    # without knowing whether the measurement inside that stratum reproduces itself at all.
    $P scripts/run_effects_fit.py "$EFFECTS" \
      --target-genes "$F" \
      --layers string=$V/derived/string64.npz \
      --kinds mean_effect linear bilinear --folds 5 --inner-folds 2 --seed 0 \
      --ridge-grid 0.01 1 100 10000 --inner-max-score 400 --split-half \
      --out "$R/resp_${LINE}_${SRC}_${STRAT}.json"
  done
done
echo "===== done ====="
