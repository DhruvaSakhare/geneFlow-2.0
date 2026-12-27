#!/bin/bash
#BSUB -J gf2-sweep
#BSUB -q milan
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 4:00
#BSUB -o logs/sweep_%J.out
#BSUB -e logs/sweep_%J.err
#
# Checks 3 and 4 on the mean-effect floor: is the informed arm shrunk toward the mean by a penalty
# nobody tuned, and where does whatever gain it has actually live?
set -e
# Unbuffered, so progress and partial tables are visible in the log while the job runs rather
# than only when the process exits. A long job that prints nothing is indistinguishable from a
# hung one, and this session wasted several checks on that.
export PYTHONUNBUFFERED=1
cd /work3/s225191/geneflow2/code
P=/work3/s225191/geneflow2/venv/bin/python
D=/work3/s225191/geneflow2/data
V=/work3/s225191/vcc/data

for KIND in bilinear linear; do
  echo ""
  echo "######## $KIND over STRING, penalty sweep ########"
  $P scripts/sweep_penalty.py configs/data/two_stage.yaml --dataset kolf21j \
    --kind $KIND \
    --gene-features $V/derived/string64.npz \
    --target-genes $D/layer_overlap_four.json \
    --out /work3/s225191/geneflow2/runs/sweep_${KIND}_string.json
done
