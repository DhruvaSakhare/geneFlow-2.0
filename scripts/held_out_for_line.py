#!/usr/bin/env python
"""Write the held-out perturbation list for a line that has never been fitted.

Three things have to be true of that list, and each has gone wrong at least once in this project:

- Every perturbation in it must have BOTH halves, or the split-half ceiling is measured on a
  different set from the arms and cannot be read as headroom.
- It must be restricted to the genes all four layers cover, because coverage is not missing at
  random -- the genes a layer omits are systematically harder, so reading each layer at its own
  coverage flatters whichever covers more.
- It must be the same SIZE across lines. delta Pearson over 1,500 held-out perturbations is not the
  same quantity as over 236, so leaving each line at its own count would put two different
  measurements in one column of the cross-line table.

    python scripts/held_out_for_line.py data/k562ess_effects.npz \
        --layers string=... depmap=... go=... esmc=... \
        --size 240 --out data/held_k562ess_240.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geneflow.data.gene_lists import read_gene_list
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("held_out_for_line")


def perturbations_with_both_halves(path: str) -> list[str]:
    """The line's perturbations that can contribute to a split-half ceiling."""
    with np.load(path, allow_pickle=False) as handle:
        names = [str(t) for t in handle["targets"]]
        if "effects_half0" not in handle or "effects_half1" not in handle:
            raise SystemExit(
                f"{path} carries no halves, so this line cannot have a ceiling. Rebuild its "
                "effects with --halves rather than reporting arms against no reference."
            )
        a, b = handle["effects_half0"], handle["effects_half1"]
        usable = (np.abs(a).sum(axis=1) > 0) & (np.abs(b).sum(axis=1) > 0)
    keep = [n for n, ok in zip(names, usable, strict=True) if ok]
    logger.info("%d perturbations, %d with both halves", len(names), len(keep))
    if not keep:
        raise SystemExit(f"no perturbation in {path} has both halves")
    return keep


def covered_by_every_layer(names: list[str], layers: dict[str, str]) -> list[str]:
    """Those of them that every knowledge layer has a vector for."""
    covered = set(names)
    for name, path in layers.items():
        with np.load(path, allow_pickle=False) as handle:
            genes, have = handle["genes"], handle["have"]
        here = {str(g) for g, ok in zip(genes, have, strict=True) if ok}
        logger.info("%-8s covers %d of %d", name, len(covered & here), len(names))
        covered &= here
    logger.info("all layers %d of %d", len(covered), len(names))
    if not covered:
        raise SystemExit("no held-out perturbation is covered by every layer")
    return sorted(covered)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("effects", help="the line's prebuilt effects npz")
    parser.add_argument("--layers", nargs="+", required=True, help="name=path.npz")
    parser.add_argument(
        "--restrict-to",
        default=None,
        help="a gene list to intersect with first, e.g. another line's targets when the held-out "
        "set has to be rankable from that line. Without it a random 240 of a genome-wide screen "
        "shares only a fraction with any other line, which is too few to stratify.",
    )
    parser.add_argument("--size", type=int, default=240)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    configure_logging()

    layers = dict(item.split("=", 1) for item in args.layers)
    names = perturbations_with_both_halves(args.effects)
    if args.restrict_to:
        allowed = set(read_gene_list(args.restrict_to))
        names = [n for n in names if n in allowed]
        logger.info("%d of them are in %s", len(names), args.restrict_to)
        if not names:
            raise SystemExit(f"no perturbation of this line is in {args.restrict_to}")
    genes = covered_by_every_layer(names, layers)
    if len(genes) > args.size:
        pick = np.random.default_rng(args.seed).choice(len(genes), size=args.size, replace=False)
        genes = [genes[i] for i in sorted(pick)]
    logger.info("held out %d", len(genes))
    Path(args.out).write_text(json.dumps({"perturbations": genes}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
