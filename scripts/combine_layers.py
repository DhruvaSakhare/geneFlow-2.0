#!/usr/bin/env python
"""Concatenate several knowledge layers into one emb/have/genes npz.

The grid asks what each layer carries and what they carry together, and concatenation is the
default way to add a layer -- one wider vector, the model free to use any part of it. This writes
that wider vector as an ordinary layer file, so a combination is scored by exactly the same code
path as a single layer rather than by a special case.

Two decisions worth stating, because both could reasonably go the other way:

**A gene is covered only if EVERY constituent layer covers it.** The alternative, zero-filling the
missing part, would quietly change what the model is given: a gene with STRING but no GO would
arrive with 64 real numbers and 64 zeros, and zeros are a value, not an absence. The model cannot
tell "this gene has no GO annotation" from "this gene's GO coordinates are all zero", so it would
learn to read the zero block as a feature. Restricting to the intersection costs genes and keeps
the question answerable.

**Each layer is standardised before concatenation.** Layers arrive on different scales -- SVD
components of a binary matrix are not comparable in magnitude with PCA components of a correlation
matrix -- and a single ridge penalty applied across both would regularise them unequally, which
would look like one layer being less useful than the other.

    python scripts/combine_layers.py --layers string=a.npz go=b.npz --out string_go.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("combine_layers")


def _read(path: Path) -> tuple[dict[str, np.ndarray], int]:
    with np.load(path, allow_pickle=False) as handle:
        missing = {"emb", "have", "genes"} - set(handle.files)
        if missing:
            raise SystemExit(f"{path} has no {sorted(missing)}; expected the emb/have/genes layout")
        emb, have, genes = handle["emb"], handle["have"], handle["genes"]
    vectors = {
        str(gene): emb[row] for row, (gene, ok) in enumerate(zip(genes, have, strict=True)) if ok
    }
    return vectors, int(emb.shape[1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", nargs="+", required=True, metavar="NAME=PATH")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--no-standardise",
        action="store_true",
        help="concatenate raw, which makes one ridge penalty act unequally across the layers",
    )
    parser.add_argument(
        "--equalise-blocks",
        action="store_true",
        help="after standardising, divide each layer by the square root of its width, so every "
        "layer contributes the same TOTAL variance to the design rather than a share "
        "proportional to how many columns it brought. Standardising alone equalises the scale of "
        "each column and not of each layer: a 960-wide ESM-C block beside a 64-wide STRING block "
        "supplies fifteen times the variance, so a combined arm could beat a single one purely "
        "on width. Run it both ways -- if the ordering only holds one way, width was the finding.",
    )
    args = parser.parse_args()
    configure_logging()

    parts: dict[str, dict[str, np.ndarray]] = {}
    widths: dict[str, int] = {}
    for item in args.layers:
        if "=" not in item:
            raise SystemExit(f"--layers takes NAME=PATH, got {item!r}")
        name, _, path = item.partition("=")
        parts[name], widths[name] = _read(Path(path))
        logger.info("%s: %d genes, %d-wide", name, len(parts[name]), widths[name])

    shared = sorted(set.intersection(*(set(v) for v in parts.values())))
    if not shared:
        raise SystemExit("the layers share no gene, so there is nothing to concatenate")
    logger.info(
        "%d genes covered by every layer, from %s",
        len(shared),
        ", ".join(f"{name} {len(v)}" for name, v in parts.items()),
    )

    blocks = []
    for name in parts:
        block = np.stack([parts[name][gene] for gene in shared]).astype(np.float64)
        if not args.no_standardise:
            centre = block.mean(axis=0)
            scale = block.std(axis=0)
            # A column of zero variance carries no information; dividing by its zero scale would
            # turn it into NaN and poison every downstream fit.
            scale[scale == 0] = 1.0
            block = (block - centre) / scale
        if args.equalise_blocks:
            block = block / np.sqrt(block.shape[1])
        blocks.append(block.astype(np.float32))

    emb = np.concatenate(blocks, axis=1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        emb=emb,
        have=np.ones(len(shared), dtype=bool),
        genes=np.asarray(shared),
        meta=np.asarray(
            json.dumps(
                {
                    "layers": {name: widths[name] for name in parts},
                    "standardised": not args.no_standardise,
                    "equalised_blocks": args.equalise_blocks,
                    "coverage": "intersection of the constituent layers",
                }
            )
        ),
    )
    logger.info("wrote %s: %d genes x %d", out, len(shared), emb.shape[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
