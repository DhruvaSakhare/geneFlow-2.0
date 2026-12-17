"""Build and cache the conditioning sources.

TF activities need decoupleR and CollecTRI; STRING, GO, DepMap and ESM-C need their own downloads.
None of those run inside the training loop, so they are built once here and cached.

    python scripts/build_conditioning.py --config configs/train/default.yaml --out data/conditioning
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--sources",
        nargs="*",
        default=None,
        help="subset of sources to build; defaults to every enabled one in the config",
    )
    parser.parse_args()

    raise NotImplementedError(
        "scripts/build_conditioning.py: build each enabled conditioning source and cache it "
        "under --out, with a coverage report per source."
    )


if __name__ == "__main__":
    raise SystemExit(main())
