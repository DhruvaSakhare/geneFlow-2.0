"""Encode a Perturb-seq dataset with the configured foundation model and cache the latents.

Encoding is the expensive part and the encoder is frozen, so it runs once per dataset rather than
inside the training loop.

    python scripts/encode_cells.py --config configs/train/default.yaml \
        --input data/perturb_seq/K562.h5ad --out data/latents/K562.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.parse_args()

    raise NotImplementedError(
        "scripts/encode_cells.py: load the config, build the encoder, stream the .h5ad in "
        "batches and write latents plus obs metadata to --out."
    )


if __name__ == "__main__":
    raise SystemExit(main())
