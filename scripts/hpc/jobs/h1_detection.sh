#!/bin/bash
#BSUB -J gf2-h1-detection
#BSUB -q milan
#BSUB -n 4
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 2:00
#BSUB -o logs/h1_detection_%J.out
#BSUB -e logs/h1_detection_%J.err
#
# DETECTION RATES ON H1'S WHOLE CONTROL SET, NOT A CAPPED SAMPLE OF IT.
#
# `data/h1_detection.npz` records `cells__vcc2025:H1 = 10000`. That is the file the whole
# expression-pruning comparison was run against on 29 Dec, and it is a sample: the H1 config pins
# `read.max_control_cells: 10000`, which bound while the matrix was being READ, so the job's
# `--max-control-cells 20000` was applied to an already-capped matrix and did nothing. The flag
# only ever worked downwards.
#
# The pruning result (pruning to expressed genes makes the two-hop arm WORSE, not better) cannot go
# into a writeup resting on a quarter of the control cells, because a detection rate from a sample
# is the same array as one from the whole set -- nothing about the file says which it is. So the
# thresholds are regenerated here with the cap lifted and a FLOOR DEMANDED: --require-min-cells
# refuses to write at all if fewer cells arrive than this job thinks it is entitled to, which is
# the only way the mistake could have been caught the first time.
#
# Written to a NEW path. The 10,000-cell file stays, so the pruning comparison can be rerun on both
# and the difference attributed to sample size rather than guessed at.
#
# CPU only. This reads h5ads and takes a column mean; nothing here touches a GPU.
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

CODE=${GF_CODE:-/work3/s225191/geneflow2/code-afio0y}
if [ ! -d "$CODE" ]; then
  echo "MISSING $CODE. Snapshot the committed tree before submitting:"
  echo "  git clone --branch <branch> --depth 1 <repo> $CODE"
  echo "Refusing the shared directory, which another thread's sync may have replaced."
  exit 1
fi
cd "$CODE"
export PYTHONPATH=$CODE/src:$CODE:${PYTHONPATH:-}
P=/work3/s225191/geneflow2/venv/bin/python

echo "--- library provenance"
GENEFLOW_FILE=$($P -c "import geneflow; print(geneflow.__file__)")
echo "$GENEFLOW_FILE"
case "$GENEFLOW_FILE" in
  "$CODE"/*) ;;
  *)
    echo "geneflow resolves to $GENEFLOW_FILE, which is NOT under $CODE."
    echo "The venv's editable install (code/src) is winning over the snapshot. Refusing to run."
    exit 1
    ;;
esac

if ! $P scripts/expressed_genes.py --help 2>&1 | grep -q -- "--require-min-cells"; then
  echo "$CODE/scripts/expressed_genes.py has no --require-min-cells — not the branch this job"
  echo "needs. Without it the cap can bind again and the output would not say so."
  exit 1
fi

D=/work3/s225191/geneflow2/data
OUT=${OUT:-$D/h1_detection_full.npz}
# 38,176 is what `adata_Training.h5ad` alone carries; the config lists three files under one
# context against a shared barcode ledger, so the union can only be larger. The floor is set just
# under the number we know about rather than at a guess for the union.
MIN=${REQUIRE_MIN_CELLS:-38000}

echo "--- settings"
echo "OUT=$OUT"
echo "REQUIRE_MIN_CELLS=$MIN"

$P scripts/expressed_genes.py --config configs/data/vcc2025_h1.yaml \
  --context vcc2025:H1 \
  --max-control-cells 100000000 \
  --require-min-cells "$MIN" \
  --out "$OUT"

echo "--- what was written"
$P - "$OUT" "$D/h1_detection.npz" <<'PY'
import sys

import numpy as np

for path in sys.argv[1:]:
    try:
        handle = np.load(path, allow_pickle=True)
    except OSError:
        print(f"{path}: absent")
        continue
    rate = handle["rate__vcc2025:H1"]
    cells = int(handle["cells__vcc2025:H1"][0])
    counts = {t: int((rate > t).sum()) for t in (0.01, 0.05, 0.10, 0.25)}
    print(f"{path}: {cells} control cells, {len(rate)} genes, detected above " + ", ".join(
        f"{100 * t:.0f}%: {n}" for t, n in counts.items()
    ))
PY

echo "===== done ====="
