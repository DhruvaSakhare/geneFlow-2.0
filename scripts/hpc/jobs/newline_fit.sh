#!/bin/bash
# One line's fifteen-configuration fit, for a line that has never had one: K562 essential, K562
# genome-wide, RPE1, HepG2, Jurkat. Set LINE and EFFECTS; submit with -J, -o and -e of your own.
#
# The held-out list is built here rather than reused. `layer_overlap_four.json` belongs to the
# KOLF/X-Atlas panel and shares no genes with these lines, and H1's list shares none with anything.
# It is the intersection of this line's perturbations that have BOTH halves with all four layers'
# coverage, sampled down to 240 -- the scale the other lines were scored at. The sample is about
# comparability, not runtime: delta Pearson over 1,500 held-out perturbations is not the same
# quantity as over 236, so leaving each line at its own count would put two different measurements
# in one column.
set -e
export PYTHONUNBUFFERED=1
: "${LINE:?set LINE}"
: "${EFFECTS:?set EFFECTS}"
CODE="${CODE:-/work3/s225191/geneflow2/code}"
cd "$CODE"
export PYTHONPATH="$CODE/src:$CODE:$PYTHONPATH"
P=/work3/s225191/geneflow2/venv/bin/python
D=/work3/s225191/geneflow2/data
V=/work3/s225191/vcc/data
OUT="${OUT:-/work3/s225191/geneflow2/runs/lm_$LINE}"
mkdir -p "$OUT"

if [ ! -f "$D/held_${LINE}_240.json" ]; then
  echo "===== $LINE: perturbations with both halves ====="
  $P - "$EFFECTS" "$D/targets_$LINE.json" <<'PY'
import json
import sys

import numpy as np

# A perturbation missing either half cannot contribute to the split-half ceiling, and a table whose
# ceiling is measured on a different set from its arms cannot be read as headroom.
with np.load(sys.argv[1], allow_pickle=False) as handle:
    names = [str(t) for t in handle["targets"]]
    a, b = handle["effects_half0"], handle["effects_half1"]
    usable = (np.abs(a).sum(axis=1) > 0) & (np.abs(b).sum(axis=1) > 0)
keep = [n for n, ok in zip(names, usable, strict=True) if ok]
print(f"{len(names)} perturbations, {len(keep)} with both halves", file=sys.stderr)
if not keep:
    raise SystemExit("no perturbation has both halves; this line cannot carry a ceiling")
with open(sys.argv[2], "w") as out:
    json.dump({"perturbations": keep}, out)
PY
  echo "===== $LINE: the genes all four layers cover ====="
  $P scripts/layer_overlap.py --targets "$D/targets_$LINE.json" \
    --layers string=$V/derived/string64.npz depmap=$V/derived/depmap64.npz \
      go=$D/go64.npz esmc=$D/esmc64.npz \
    --out "$D/held_${LINE}_all.json"
  $P - "$D/held_${LINE}_all.json" "$D/held_${LINE}_240.json" <<'PY'
import json
import sys

import numpy as np

from geneflow.data.gene_lists import read_gene_list

genes = sorted(read_gene_list(sys.argv[1]))
if len(genes) > 240:
    pick = np.random.default_rng(0).choice(len(genes), size=240, replace=False)
    genes = [genes[i] for i in sorted(pick)]
print(f"held out {len(genes)} of the covered genes", file=sys.stderr)
with open(sys.argv[2], "w") as out:
    json.dump({"perturbations": genes}, out)
PY
fi

export HELD="$D/held_${LINE}_240.json"
export FOLDS="${FOLDS:-5}"
export INNER="${INNER:-2}"
export GRID="${GRID:-0.01 1 100 10000}"
export INNER_MAX="${INNER_MAX:-400}"
export OUT
exec bash "$CODE/scripts/hpc/jobs/layer_matrix.sh"
