#!/usr/bin/env python
"""Did pooling across cell lines ever help, or only hurt less when there was less of it?

The unfiltered seven-context fit collapsed: linear 0.578 to 0.188, bilinear 0.614 to 0.236, with the
per-line floor unmoved at 0.644. The reading was that the gene-to-response mapping is line-specific
and the donors pull it away from KOLF2.1J. But that reading assumes the donors were contributing
something in the filtered fit, and nothing has measured it.

Three variants, same held-out genes and the same per-line floor:

* **scored_only** -- fit on the scored line's own training perturbations, no donors at all. The
  control nobody has run. If this matches or beats the pooled fit, then pooling never helped and the
  filtered result was the scored line's own data working *despite* the donors rather than because of
  them. That is a stronger and more awkward claim than "the mapping is line-specific", so it needs
  measuring rather than inferring.
* **balanced** -- pooled, but each donor line subsampled so the donors together contribute no more
  rows than the scored line. Subsampling rather than sample weights, because the closed-form solvers
  take no weight argument and bolting one on would be a new code path to trust on the strength of
  the number it produced.
* **pooled** -- every row, as the grid fits it now.

Row counts per line are printed for each variant, because that is the quantity doing the work and a
metric without it cannot be interpreted.

    python scripts/run_perline_fit.py configs/data/seven_context_full.yaml \
        --score-context kolf21j:KOLF2.1J --gene-features string64.npz --target-genes overlap.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from geneflow.data.gene_lists import read_gene_list
from geneflow.data.harmonise import GeneSpacePolicy, build_gene_space
from geneflow.data.loaders import dataset_feature_axis, load_populations
from geneflow.data.multi import merge_populations
from geneflow.data.registry import specs_from_config
from geneflow.models.predictor import PopulationData
from geneflow.utils.logging import configure_logging, get_logger

# Importing a sibling script only works when the repository root is on sys.path, which is true when
# this is run from the root and false when a scheduler launches it any other way. Two cluster jobs
# died on "No module named 'scripts'" after loading their data, so the root is put on the path here
# rather than left to the launch command to remember.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logger = get_logger("perline_fit")


def _rows_per_line(data: PopulationData) -> Counter[str]:
    """Perturbed populations per cell line -- the quantity that decides who wins a pooled fit."""
    return Counter(key.cell_line for key in data.perturbed)


def _restrict_lines(
    data: PopulationData,
    keep: set[str],
    *,
    cap_per_line: int | None = None,
    exempt: str | None = None,
    seed: int = 0,
) -> PopulationData:
    """A copy holding only ``keep``'s lines, optionally subsampled to ``cap_per_line`` each.

    Subsampling is by perturbation, not by cell, because the fit's unit is the perturbation: each
    contributes one mean effect vector. Dropping cells would shrink the lines without changing how
    many votes they cast.

    ``exempt`` names a line the cap does not apply to -- the scored line, which must keep every row
    it has, since the point of the balanced variant is to stop it being outvoted rather than to
    shrink it too.
    """
    rng = np.random.default_rng(seed)
    chosen: list = []
    for line in sorted(keep):
        keys = sorted(
            (key for key in data.perturbed if key.cell_line == line),
            key=lambda key: key.target_gene,
        )
        if cap_per_line is not None and line != exempt and len(keys) > cap_per_line:
            index = rng.choice(len(keys), size=cap_per_line, replace=False)
            keys = [keys[i] for i in sorted(index)]
        chosen += keys
    return PopulationData(
        control={line: matrix for line, matrix in data.control.items() if line in keep},
        perturbed={key: data.perturbed[key] for key in chosen},
        feature_names=list(data.feature_names),
        control_batch={
            line: value
            for line, value in (data.control_batch or {}).items()
            if line in keep
        }
        or None,
        perturbed_batch={
            key: value
            for key, value in (data.perturbed_batch or {}).items()
            if key in set(chosen)
        }
        or None,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--score-context", required=True)
    parser.add_argument("--gene-features", required=True)
    parser.add_argument("--target-genes", required=True)
    parser.add_argument("--kinds", nargs="+", default=["mean_effect", "linear", "bilinear"])
    parser.add_argument("--max-cells-per-group", type=int, default=50)
    parser.add_argument("--n-cells", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    configure_logging()

    # Imported here so --help works without the heavier evaluation stack.
    from geneflow.evaluation.report import run_baselines as score_arms
    from scripts.run_grid_multicontext import _split  # the held-out genes leave EVERY line

    cfg = yaml.safe_load(Path(args.config).read_text())
    specs = [
        dataclasses.replace(
            spec,
            read=dataclasses.replace(spec.read, max_cells_per_group=args.max_cells_per_group),
        )
        for spec in specs_from_config(cfg)
    ]
    # One gene space for every dataset, exactly as the grid builds it -- the same pair of calls
    # rather than a third spelling, so the two runs are comparable column by column.
    gene_space = list(
        build_gene_space(
            {spec.name: dataset_feature_axis(spec) for spec in specs},
            policy=GeneSpacePolicy.INTERSECTION,
        ).genes
    )
    logger.info("gene axis: %d genes across %d datasets", len(gene_space), len(specs))
    data = merge_populations(load_populations(specs, gene_space=gene_space), specs)

    named = read_gene_list(args.target_genes)
    if named is None:
        raise SystemExit(f"{args.target_genes} holds no gene list")
    score_line = args.score_context
    train, test = _split(data, score_line, set(named))

    counts = _rows_per_line(train)
    scored_rows = counts[score_line]
    donors = sorted(set(counts) - {score_line})
    # Donors together get no more rows than the scored line: an even split between "this line" and
    # "every other line", rather than the 3:1 against the scored line that the pooled fit produces.
    cap = max(1, scored_rows // max(1, len(donors)))
    print(f"\nrows per line in the pooled fit: {dict(counts)}")
    print(f"scored line {score_line} has {scored_rows}; donors capped at {cap} each in 'balanced'")

    with np.load(args.gene_features, allow_pickle=False) as handle:
        features = {
            str(gene): handle["emb"][row]
            for row, (gene, ok) in enumerate(zip(handle["genes"], handle["have"], strict=True))
            if ok
        }

    # Donor identity, which Dhruva's question about H1 opened up. H1 is a human EMBRYONIC stem
    # line, so it is pluripotent like KOLF2.1J, while the rest are cancer or immortalised somatic
    # lines. If cell-type similarity is what makes a donor useful, H1 should transfer better than
    # the somatic pool despite contributing a fraction of the rows. If it does not, that is either
    # "cell type does not help" or "300 perturbations is too few to tell" -- which is why the row
    # counts are printed beside every variant and the result is a comparison, not a verdict.
    pluripotent = {line for line in counts if "H1" in line}
    somatic = sorted(set(counts) - pluripotent - {score_line})

    variants = {
        "scored_only": _restrict_lines(train, {score_line}),
        "balanced": _restrict_lines(train, set(counts), cap_per_line=cap, exempt=score_line),
        "pooled": train,
    }
    if pluripotent:
        variants["pluripotent_donor"] = _restrict_lines(train, pluripotent | {score_line})
    if somatic:
        variants["somatic_donors"] = _restrict_lines(train, set(somatic) | {score_line})

    results: dict[str, dict] = {}
    for name, subset in variants.items():
        rows = _rows_per_line(subset)
        print(f"\n######## {name}: {sum(rows.values())} rows, {dict(rows)} ########")
        scored = score_arms(
            subset,
            test,
            score_line,
            cfg={
                "bilinear": {"fallback": "bias"},
                "linear": {"fallback": "global"},
                "mean_effect": {"per_line": True},
            },
            gene_features=features,
            kinds=tuple(args.kinds),
            n_cells=args.n_cells,
            top_k=args.top_k,
            seed=0,
        )
        results[name] = {
            "rows_per_line": dict(rows),
            "arms": {kind: dict(values) for kind, values in scored.items()},
        }
        if args.out:
            Path(args.out).write_text(json.dumps(results, indent=2))

    if args.out:
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
