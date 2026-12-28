#!/bin/bash
#BSUB -J gf2-perline
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 6:00
#BSUB -o logs/perline_%J.out
#BSUB -e logs/perline_%J.err
#
# Did pooling across cell lines ever help? Three variants on the unfiltered seven contexts:
# the scored line alone, a balanced pool where donors cannot outvote it, and the pool as it stands.
set -e
export PYTHONUNBUFFERED=1
cd /work3/s225191/geneflow2/code
export PYTHONPATH=/work3/s225191/geneflow2/code:$PYTHONPATH
/work3/s225191/geneflow2/venv/bin/python scripts/run_perline_fit.py \
  configs/data/seven_context_full.yaml \
  --score-context kolf21j:KOLF2.1J \
  --gene-features /work3/s225191/vcc/data/derived/string64.npz \
  --target-genes /work3/s225191/geneflow2/data/layer_overlap_four.json \
  --kinds mean_effect linear bilinear \
  --out /work3/s225191/geneflow2/runs/perline_string.json
