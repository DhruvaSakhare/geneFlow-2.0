#!/bin/sh
### Tiny verification job: import geneflow, print the resolved config, report the GPU, exit.
### Submit with:  sh scripts/hpc/submit.sh check
#BSUB -J geneflow2-check
#BSUB -q gpua100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "rusage[mem=2GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 00:05
#BSUB -o logs/check_%J.out
#BSUB -e logs/check_%J.err

# geneflow-queue: gpu -- this job trains or encodes on an accelerator and needs one.

set -eu

GENEFLOW_ENV="${GENEFLOW_ENV:-/work3/$USER/geneflow2/venv}"
CONFIG="${CONFIG:-configs/train/default.yaml}"
. "$GENEFLOW_ENV/bin/activate"
cd "$LS_SUBCWD"

echo "Job: ${LSB_JOBID:-local}  Node: $(hostname)  Start: $(date)"
nvidia-smi || true
python - "$CONFIG" <<'PY'
import json
import sys

import torch
import yaml

import geneflow
from geneflow.utils.config import load_config

print("geneflow", geneflow.__version__, geneflow.__file__)
print("torch", torch.__version__, "cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
print("--- resolved config:", sys.argv[1])
print(yaml.safe_dump(json.loads(json.dumps(load_config(sys.argv[1]))), sort_keys=False))
PY
echo "geneflow check OK"
