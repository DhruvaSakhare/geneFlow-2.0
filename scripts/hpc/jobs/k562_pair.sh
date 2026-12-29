#!/bin/bash
#BSUB -J gf2-k562pair
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=64GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 23:00
#BSUB -o logs/k562pair_%J.out
#BSUB -e logs/k562pair_%J.err
#
# The essential-vs-genome-wide comparison on a COMMON readout panel, at a memory a two-host queue
# will actually schedule.
#
# The 8,248-gene build of K562 genome-wide needs 123 GB even at float32, because that line has
# 1,241,236 (target, batch) groups, and a 180 GB job sat pending behind another user's reservation
# on the only two milan hosts. Memory here is groups x genes, and the group count is a property of
# the screen, so the readout panel is the only term that can move: at a 50% detection threshold
# both lines come out near 2,500 genes, which is ~37 GB.
#
# Both lines are rebuilt on the INTERSECTION of their two panels rather than the genome-wide one
# being narrowed alone. delta Pearson is an average over the panel, so two lines read on different
# panels are two different quantities -- and this pair exists precisely to be compared. K562
# essential keeps its 8,561-gene numbers as well; if the narrow and wide readouts disagree on that
# line, the panel is doing work and the pair has to be read with that in mind.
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
PANEL="$D/panels/k562_common_half.json"

if [ ! -f "$PANEL" ]; then
  for PAIR in "k562ess:replogle_2022_k562_essential.h5ad" "k562gwps:replogle_2022_k562_gwps.h5ad"; do
    L=${PAIR%%:*}; F=${PAIR##*:}
    [ -f "$D/panels/${L}_half.json" ] || $P scripts/expressed_panel.py \
      --h5ad "$V/public/$F" --target-col gene --control-label non-targeting \
      --var-key gene_name --min-fraction 0.5 --out "$D/panels/${L}_half.json"
  done
  $P -c "
import json, sys
from geneflow.data.gene_lists import read_gene_list
a = set(read_gene_list(sys.argv[1])); b = set(read_gene_list(sys.argv[2]))
common = sorted(a & b)
print(f'{len(a)} and {len(b)} genes at 50% detection, {len(common)} in common', file=sys.stderr)
if len(common) < 500:
    raise SystemExit('too few genes in common to read an effect on')
json.dump({'genes': common, 'source': 'both K562 panels at 50% detection in control cells'},
          open(sys.argv[3], 'w'))
" "$D/panels/k562ess_half.json" "$D/panels/k562gwps_half.json" "$PANEL"
fi

for PAIR in "k562ess_common:replogle_2022_k562_essential.h5ad" "k562gwps_common:replogle_2022_k562_gwps.h5ad"; do
  L=${PAIR%%:*}; F=${PAIR##*:}
  echo "########## $L ##########"
  [ -f "$D/${L}_effects.npz" ] || $P scripts/build_effects.py "$V/public/$F" \
    --panel "$PANEL" --var-key gene_name --target-col gene --batch-col batch \
    --control-label non-targeting --row-block 20000 --halves --sums-dtype float32 \
    --out "$D/${L}_effects.npz"
  [ -f "$D/held_${L}_240.json" ] || $P scripts/held_out_for_line.py "$D/${L}_effects.npz" \
    --layers string=$V/derived/string64.npz depmap=$V/derived/depmap64.npz \
      go=$D/go64.npz esmc=$D/esmc64.npz \
    --size 240 --out "$D/held_${L}_240.json"
  echo "===== $L: the ceiling, between halves and at full depth ====="
  $P scripts/run_effects_fit.py "$D/${L}_effects.npz" --target-genes "$D/held_${L}_240.json" \
    --layers string=$V/derived/string64.npz \
    --kinds mean_effect --folds 5 --inner-folds 2 --seed 0 --split-half \
    --out "$R/${L}_ceiling.json"
  echo "===== $L: floor, linear and bilinear over STRING, both channel sets ====="
  $P scripts/run_effects_fit.py "$D/${L}_effects.npz" --target-genes "$D/held_${L}_240.json" \
    --layers string=$V/derived/string64.npz string_clean=$D/string_clean64.npz \
    --kinds mean_effect linear bilinear --folds 5 --inner-folds 2 --seed 0 \
    --ridge-grid 0.01 1 100 10000 --inner-max-score 400 \
    --out "$R/${L}_string.json"
done
echo "===== done ====="
