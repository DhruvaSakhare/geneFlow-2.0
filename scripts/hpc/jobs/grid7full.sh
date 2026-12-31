#!/bin/bash
#BSUB -J gf2-grid7full
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 8:00
#BSUB -o logs/grid7full_%J.out
#BSUB -e logs/grid7full_%J.err
#
# The layer grid fitted ACROSS seven contexts. The five-context grid fitted on KOLF2.1J's own
# perturbations, so this is the first run where the knowledge-to-effect map sees X-Atlas's
# genome-wide gene set -- the test of whether "the layers carry almost nothing" is about the
# layers or about having only 2,598 distinct training genes.
set -e
# Unbuffered, so the per-layer tables appear in the log while the job runs.
export PYTHONUNBUFFERED=1
cd /work3/s225191/geneflow2/code
P=/work3/s225191/geneflow2/venv/bin/python
D=/work3/s225191/geneflow2/data
V=/work3/s225191/vcc/data

$P scripts/run_grid_multicontext.py configs/data/seven_context_full.yaml \
  --score-context kolf21j:KOLF2.1J \
  --target-genes $D/layer_overlap_four.json \
  --kinds mean_effect linear bilinear \
  --layers string=$V/derived/string64.npz depmap=$V/derived/depmap64.npz \
           esmc=$D/esmc64.npz go=$D/go64.npz \
           string+go=$D/comb_string_go.npz all-four=$D/comb_all.npz \
  --out /work3/s225191/geneflow2/runs/grid7_full.json
