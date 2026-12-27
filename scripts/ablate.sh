#!/bin/sh
### Submit the ablation sweep on DTU GBAR (LSF).
###
###   geneflow ablate --config configs/train/default.yaml --dry-run   # look first
###   geneflow ablate --config configs/train/default.yaml             # write the plan
###   sh scripts/ablate.sh                                            # submit it
###
### The plan is the full model on every fold first, then one layer removed at a time and
### RETRAINED on the same data, the same folds and the same seeds. Eight layers over seven
### held-out lines plus the full model is 63 jobs, so check the plan before submitting.
###
### Stop after the full-model arm with:  ARM=full sh scripts/ablate.sh

set -eu

PLAN="${PLAN:-runs/ablation/plan.jsonl}"
ARM="${ARM:-all}"                                  # all | full | minus
CONFIG="${CONFIG:-configs/train/default.yaml}"
. scripts/hpc/config.sh

if [ ! -f "$PLAN" ]; then
    echo "no plan at $PLAN — run: geneflow ablate --config $CONFIG" >&2
    exit 1
fi

total=$(wc -l < "$PLAN" | tr -d ' ')
echo "plan: $PLAN ($total runs), arm: $ARM"

# From the Mac, send the code once rather than once per job.
on_cluster || sh scripts/hpc/sync.sh

submitted=0
while IFS= read -r line; do
    [ -n "$line" ] || continue

    run_id=$(printf '%s' "$line" | sed -n 's/.*"run_id": *"\([^"]*\)".*/\1/p')
    held_out=$(printf '%s' "$line" | sed -n 's/.*"held_out_line": *"\([^"]*\)".*/\1/p')
    seed=$(printf '%s' "$line" | sed -n 's/.*"seed": *\([0-9]*\).*/\1/p')
    layers=$(printf '%s' "$line" | sed -n 's/.*"layers": *\[\([^]]*\)\].*/\1/p' | sed 's/"//g; s/,/ /g')

    case "$ARM" in
        full)  case "$run_id" in full__*) ;; *) continue ;; esac ;;
        minus) case "$run_id" in minus_*) ;; *) continue ;; esac ;;
        all)   ;;
        *)     echo "unknown ARM: $ARM" >&2; exit 1 ;;
    esac

    echo "submitting $run_id  (held out $held_out, seed $seed)"
    # stdin is the plan, and ssh would swallow the rest of it.
    sh scripts/hpc/submit.sh scripts/train_ablation.sh --no-sync --name "gf2-$run_id" \
        --config "$CONFIG" --held-out-line "$held_out" --set "RUN_ID=$run_id" \
        --set "RUN_SEED=$seed" --set "RUN_LAYERS=$layers" </dev/null
    submitted=$((submitted + 1))
done < "$PLAN"

echo "submitted $submitted jobs; checkpoints under $GENEFLOW_WORK/ablation/"
