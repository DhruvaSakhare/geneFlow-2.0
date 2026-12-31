#!/bin/bash
#BSUB -J gf2-h1dedup
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 8:00
#BSUB -o logs/h1dedup_%J.out
#BSUB -e logs/h1dedup_%J.err
#
# H1's three VCC files share the SAME 38,176 non-targeting cells, so the streaming builder read
# every control cell three times. The per-batch control MEANS are unaffected (each copy carries an
# identical batch label; zero discrepancies out of 38,176), so the effects -- and every layer score
# on them -- stand. What does not stand is the SPLIT-HALF CEILING: halves are assigned by
# alternating position inside each batch group, which is only independent if a cell appears once.
# With controls tripled, 32 of 48 control batches have an odd row count, so the same control cell
# lands in BOTH halves and the halves agree better than they should.
#
# This rebuilds H1 with the de-duplicating builder and re-measures the ceiling. Both figures get
# reported: the gap between them IS the size of the error.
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
R=/work3/s225191/geneflow2/runs

build () {  # $1 = output, $2.. = extra args
  OUTF=$1; shift
  if [ -f "$OUTF" ]; then echo "have $OUTF"; return; fi
  $P scripts/build_effects.py \
    $V/vcc2025/train/adata_Training.h5ad \
    $V/vcc2025/validation/adata_Validation.h5ad \
    $V/vcc2025/test/adata_Test.h5ad \
    --panel $D/panel_4000.json --var-key _index --target-col target_gene \
    --batch-col batch --control-label non-targeting --row-block 20000 \
    --halves --out "$OUTF" "$@"
}

echo "===== rebuilding the full H1 file, de-duplicated ====="
build $D/h1_full_dd.npz

for CAP in 100 200 400 800; do
  echo "===== rebuilding rung $CAP, de-duplicated ====="
  build $D/h1_depth${CAP}_dd.npz --targets $D/h1_deep800.json --max-cells-per-target $CAP
done

# The ceilings. Scored on exactly the panels the inflated figures were scored on, so the two
# numbers differ only by the de-duplication.
echo "===== ceiling, full H1, de-duplicated ====="
$P scripts/run_effects_fit.py $D/h1_full_dd.npz \
  --target-genes $D/h1_heldout_60.json \
  --layers string=$V/derived/string64.npz --split-half \
  --out $R/h1_dedup/split_half_full.json

for CAP in 100 200 400 800; do
  echo "===== ceiling, rung $CAP, de-duplicated ====="
  $P scripts/run_effects_fit.py $D/h1_depth${CAP}_dd.npz \
    --target-genes $D/h1_deep_heldout50.json \
    --layers string=$V/derived/string64.npz --split-half \
    --out $R/h1_dedup/split_half_depth$CAP.json
done

# And a direct check that the effects really are unchanged, which is the claim that keeps the
# four layer jobs valid. If this prints a large number the claim is wrong and the tables must go.
$P - <<'PY'
import numpy as np
a = np.load("/work3/s225191/geneflow2/data/h1_full.npz", allow_pickle=True)
b = np.load("/work3/s225191/geneflow2/data/h1_full_dd.npz", allow_pickle=True)
ta, tb = list(a["targets"]), list(b["targets"])
shared = sorted(set(ta) & set(tb))
ia = {t: i for i, t in enumerate(ta)}
ib = {t: i for i, t in enumerate(tb)}
ea = a["effects"][[ia[t] for t in shared]]
eb = b["effects"][[ib[t] for t in shared]]
d = np.abs(ea - eb)
print(f"targets: {len(ta)} before, {len(tb)} after, {len(shared)} shared")
print(f"effects max abs difference {d.max():.3e}, mean {d.mean():.3e}")
print(f"effect scale for comparison: mean abs {np.abs(ea).mean():.3e}")
for k in ("effects_half0", "effects_half1"):
    if k in a.files and k in b.files:
        ha = a[k][[ia[t] for t in shared]]
        hb = b[k][[ib[t] for t in shared]]
        print(f"{k} max abs difference {np.abs(ha - hb).max():.3e}")
PY
echo "===== done ====="
