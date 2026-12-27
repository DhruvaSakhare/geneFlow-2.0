#!/usr/bin/env python
"""Is a context's position set by its cell line, or by which dataset it came from?

The question behind this is whether to batch correct across datasets. Correction is not free: the
perturbation signal and the batch effect live in the same columns, and removing one takes some of
the other with it. So it should be answered with a measurement rather than a prior.

There is a clean natural experiment already in the data. Two datasets contribute two cell lines
each -- GSE264667 gives HepG2 and Jurkat, Replogle gives K562 and RPE1 -- so:

* if **dataset of origin** dominates, HepG2 should sit closer to Jurkat than to K562, and the
  within-dataset distances should be the small ones;
* if **cell line** dominates, those pairs should be no closer than any others, since HepG2 and
  Jurkat are about as biologically unalike as the panel contains.

A second check is biological rather than technical: H1 and KOLF2.1J are both pluripotent, so if
biology sets the geometry they should be near each other, and if they are far apart while
unrelated cancer lines sit close together, something other than biology is doing the separating.

What prompted this: reading the fitted cell-context summaries out of the existing checkpoints put
KOLF2.1J about 14.5 away from HepG2, K562 and H1, while those three sat 2.9 to 3.5 from each
other. But those three were fitted in one run and KOLF in another, so that comparison is not
sound -- hence this script, which fits every context in a single pass over one basis so the
numbers are commensurable.

    python scripts/batch_vs_line.py --config configs/data/two_stage.yaml \
        --out runs/batch_vs_line.json

It reads control cells only. Perturbed cells would confound the question: a context's perturbation
set differs between datasets, so the spread of its perturbed cells partly reflects which genes
were targeted rather than where the context sits.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from geneflow.utils.config import load_config
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("batch_vs_line")

#: Which dataset each context comes from, for the within-versus-between split.
DATASET_OF = {
    "replogle_pair:K562_essential": "replogle_pair",
    "replogle_pair:RPE1": "replogle_pair",
    "gse264667:HepG2": "gse264667",
    "gse264667:Jurkat": "gse264667",
    "vcc2025:H1": "vcc2025",
    "kolf21j:KOLF2.1J": "kolf21j",
    "xatlas:HCT116": "xatlas",
    "xatlas:HEK293T": "xatlas",
}

#: Contexts that are pluripotent, for the biology check.
PLURIPOTENT = {"vcc2025:H1", "kolf21j:KOLF2.1J"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-cells", type=int, default=2000, help="control cells a context")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    configure_logging()

    cfg = load_config(args.config)
    from geneflow.data.loaders import build_dataloaders

    # One pass, one basis, every context: the whole point is commensurability.
    loaders = build_dataloaders(cfg)
    controls = getattr(loaders, "controls", None)
    if controls is None:
        raise SystemExit(
            "this loader does not expose control latents per context. Without them the comparison "
            "cannot be made in the shared latent space, and comparing across bases would answer a "
            "different question."
        )

    means: dict[str, np.ndarray] = {}
    for context, latents in controls.items():
        matrix = np.asarray(latents, dtype=np.float64)
        if matrix.shape[0] > args.max_cells:
            matrix = matrix[: args.max_cells]
        means[context] = matrix.mean(axis=0)
        logger.info("%s: %d control cells", context, matrix.shape[0])

    if len(means) < 3:
        raise SystemExit(f"need at least three contexts to compare, got {sorted(means)}")

    within: list[tuple[str, str, float]] = []
    between: list[tuple[str, str, float]] = []
    for a, b in combinations(sorted(means), 2):
        distance = float(np.linalg.norm(means[a] - means[b]))
        bucket = within if DATASET_OF.get(a, a) == DATASET_OF.get(b, b) else between
        bucket.append((a, b, distance))

    print("\nwithin the same dataset, different cell line:")
    for a, b, d in sorted(within, key=lambda t: t[2]):
        print(f"  {a:34s} {b:34s} {d:8.3f}")
    print("\nacross datasets:")
    for a, b, d in sorted(between, key=lambda t: t[2]):
        print(f"  {a:34s} {b:34s} {d:8.3f}")

    result: dict[str, object] = {
        "within_dataset": [{"a": a, "b": b, "distance": d} for a, b, d in within],
        "across_datasets": [{"a": a, "b": b, "distance": d} for a, b, d in between],
    }
    if within and between:
        w = float(np.median([d for _, _, d in within]))
        x = float(np.median([d for _, _, d in between]))
        result["median_within"] = w
        result["median_across"] = x
        result["ratio"] = x / w if w else float("inf")
        print(f"\nmedian within-dataset {w:.3f}, median across-dataset {x:.3f}, ratio {x / w:.2f}")
        print(
            "A ratio well above 1 means dataset of origin dominates and a dataset token or a\n"
            "correction is worth considering. A ratio near 1 means cell line dominates and\n"
            "correcting would mostly remove signal."
        )
    else:
        print("\nno within-dataset pair in this config, so the comparison cannot be made.")

    pluri = [c for c in means if c in PLURIPOTENT]
    if len(pluri) == 2:
        d = float(np.linalg.norm(means[pluri[0]] - means[pluri[1]]))
        result["pluripotent_pair"] = {"a": pluri[0], "b": pluri[1], "distance": d}
        print(f"\nthe two pluripotent contexts, {pluri[0]} and {pluri[1]}: {d:.3f}")
        print("Far apart here, with unrelated cancer lines close, would say the geometry is not")
        print("biological.")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
