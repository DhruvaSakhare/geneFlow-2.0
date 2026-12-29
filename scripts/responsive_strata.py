#!/usr/bin/env python
"""Split a line's held-out perturbations into responsive and unresponsive strata.

A genome-wide screen holds thousands of perturbations, most of which do nothing detectable, so a
flat ceiling and a flat layer margin may be dilution by unresponsive targets rather than a line
that cannot be measured. Reading the same arms within a responsive stratum answers that -- but only
if the stratum was chosen WITHOUT looking at the held-out effects it is then scored against.
Choosing the test set by the quantity being predicted makes every arm and the ceiling look better
at once, and nothing in the output says so.

So the selection source is explicit, and each one's standing is written into the file:

    own     the line's own held-out effects. LEAKS. Useful only as an upper bound on what the
            stratification could possibly buy, and must be reported as that.
    half    one half of each perturbation's cells. Partly leaky, because the scored effect contains
            those cells, but far weaker than `own`: the half is half the evidence and carries its
            own sampling noise.
    line    effect magnitude in a DIFFERENT line's effects file, for the genes the two share. No
            leak at all, and the honest number -- at the cost of covering only the shared genes.

    python scripts/responsive_strata.py data/kolf_full_channel.npz --source line \
        --from-effects data/k562ess_effects.npz --targets data/layer_overlap_four.json \
        --fraction 0.5 --out-prefix data/kolf_resp
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geneflow.data.gene_lists import read_gene_list
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("responsive_strata")

STANDING = {
    "own": "LEAKS: selected on the very effects it is scored against; an upper bound only",
    "half": "partly leaks: selected on half the cells of the effect it is scored against",
    "line": "no leak: selected on another line's effects",
}


def magnitudes(path: str, *, key: str) -> dict[str, float]:
    """Effect norm per perturbation, from whichever rows the source asks for."""
    with np.load(path, allow_pickle=False) as handle:
        names = [str(t) for t in handle["targets"]]
        rows = handle[key]
        return {name: float(np.linalg.norm(rows[i])) for i, name in enumerate(names)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("effects", help="the line being stratified")
    parser.add_argument("--source", choices=sorted(STANDING), required=True)
    parser.add_argument("--from-effects", default=None, help="the other line, for --source line")
    parser.add_argument("--targets", required=True, help="the held-out list to split")
    parser.add_argument(
        "--fraction",
        type=float,
        default=0.5,
        help="the top share by effect magnitude that counts as responsive",
    )
    parser.add_argument("--out-prefix", required=True)
    args = parser.parse_args()
    configure_logging()

    held = sorted(read_gene_list(args.targets))
    if args.source == "line":
        if not args.from_effects:
            raise SystemExit("--source line needs --from-effects, another line's effects npz")
        scores = magnitudes(args.from_effects, key="effects")
    else:
        key = "effects_half0" if args.source == "half" else "effects"
        scores = magnitudes(args.effects, key=key)

    scored = [g for g in held if scores.get(g, 0.0) > 0.0]
    missing = len(held) - len(scored)
    if not scored:
        raise SystemExit(
            f"none of the {len(held)} held-out perturbations has a magnitude from this source; "
            "with --source line that usually means the two lines share no targets"
        )
    logger.info(
        "%d of %d held-out perturbations have a magnitude from %s (%d without)",
        len(scored),
        len(held),
        args.source,
        missing,
    )

    order = sorted(scored, key=lambda g: scores[g], reverse=True)
    cut = max(1, int(round(len(order) * args.fraction)))
    strata = {"responsive": order[:cut], "unresponsive": order[cut:]}
    for name, genes in strata.items():
        if not genes:
            continue
        out = Path(f"{args.out_prefix}_{name}.json")
        out.write_text(
            json.dumps(
                {
                    "perturbations": sorted(genes),
                    "stratum": name,
                    "selected_by": args.source,
                    "selection_standing": STANDING[args.source],
                    "selection_source_file": args.from_effects or args.effects,
                    "fraction": args.fraction,
                    "median_magnitude": float(np.median([scores[g] for g in genes])),
                }
            )
        )
        logger.info(
            "%s: %d perturbations, median magnitude %.3f -> %s",
            name,
            len(genes),
            float(np.median([scores[g] for g in genes])),
            out,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
