#!/bin/sh
### The baseline score table: the numbers geneFlow has to beat, on real data.
###
###   submit:  sh scripts/hpc/submit.sh baselines
###   status:  bjobs            kill:  bkill <jobid>
###
### Two runs, because the project makes two different claims and they need different splits:
###
###   1. leave-one-line-out over the Replogle pair (train on K562_essential, hold out RPE1):
###      can a model carry a perturbation's effect to a cell line it has never seen?
###   2. held-out perturbations inside the KOLF2.1J atlas: can it predict a perturbation it has
###      never seen, in a line it knows? This is the regime the fine-tune stage is for.
###
### Caps, and why each is here. Without them this job either runs out of memory or runs out of
### wall time, and neither failure says anything about the baselines:
###
###   --n-cells 100            The predictors emit one cell per observed cell by default. On the
###                            Replogle pair that was 903,000 predicted cells against 16,945
###                            observed, which is 26 GB of float32 at 7,226 genes, spent entirely
###                            on resampling the same mean. The metrics compare distributions, so
###                            100 cells per perturbation is enough to estimate them. REQUIRED on
###                            both runs: leaving it off the first run is what killed 31141215.
###   --max-perturbations 300  A sample of the perturbations, not all 1,823. Scoring is the slow
###                            part; 300 bounds it while the standard error stays small.
###   --max-cells-per-group    Caps the observed side as the loader reads it, so the h5ad sweep
###                            does not densify more than it needs.
###
### KINDS leaves out `linear`, the fourth registered baseline: it fits a regression over the
### gene features and its cost has not been measured on real data yet. Add it with
### `--set KINDS="control_mean additive linear nearest_neighbour"` once this job's timings are in.
###
### mem 16GB x 4 cores: the loader densifies one chunk at a time (chunk_size 5000 x 7,226 genes),
### and both contexts of a pair are held at once. 31141167 died at 32 GB total with chunk_size
### 50000; the chunk size is now in the dataset config, and this is the headroom that went with
### it. Re-tune from `bacct -l <jobid>`.

#BSUB -J geneflow2-baselines
#BSUB -q hpc
#BSUB -n 4
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 4:00
#BSUB -o logs/baselines_%J.out
#BSUB -e logs/baselines_%J.err
#BSUB -N

set -eu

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

GENEFLOW_ENV="${GENEFLOW_ENV:-/work3/$USER/geneflow2/venv}"
GENEFLOW_WORK="${GENEFLOW_WORK:-/work3/$USER/geneflow2}"
OUT_DIR="${OUT_DIR:-$GENEFLOW_WORK/runs/baselines}"
N_CELLS="${N_CELLS:-100}"
MAX_PERTURBATIONS="${MAX_PERTURBATIONS:-300}"
MAX_CELLS_PER_GROUP="${MAX_CELLS_PER_GROUP:-50}"
KINDS="${KINDS:-control_mean additive nearest_neighbour}"

. "$GENEFLOW_ENV/bin/activate"

cd "$LS_SUBCWD"
mkdir -p logs "$OUT_DIR"

echo "Job:    ${LSB_JOBID:-local}"
echo "Node:   $(hostname)"
echo "Caps:   $MAX_PERTURBATIONS perturbations, $N_CELLS predicted cells each"
echo "Out:    $OUT_DIR"
echo "Start:  $(date)"

# ---- 1. leave-one-line-out ---------------------------------------------------
echo
echo "=== leave-one-line-out: RPE1 held out, trained on K562_essential ==="
python scripts/run_baselines.py configs/data/replogle_pair.yaml \
    --held-out replogle_pair:RPE1 \
    --max-perturbations "$MAX_PERTURBATIONS" \
    --n-cells "$N_CELLS" \
    --max-cells-per-group "$MAX_CELLS_PER_GROUP" \
    --kinds $KINDS \
    --out "$OUT_DIR/replogle_rpe1.json"

# ---- 2. held-out perturbations ----------------------------------------------
echo
echo "=== held-out perturbations inside KOLF2.1J ==="
python scripts/run_baselines.py configs/data/kolf21j_atlas.yaml \
    --max-perturbations "$MAX_PERTURBATIONS" \
    --n-cells "$N_CELLS" \
    --max-cells-per-group "$MAX_CELLS_PER_GROUP" \
    --kinds $KINDS \
    --out "$OUT_DIR/kolf21j.json"

echo
echo "End: $(date)"
