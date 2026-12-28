#!/usr/bin/env python
"""Does the gene panel move the numbers as much as the information layers do?

The layer grid found every informed arm within half a percent of a constant mean-shift. Before more
weight rests on that ranking, it is worth knowing how much of any arm's score is decided by a choice
nobody has examined: which 4,000 of the shared genes are scored at all.

Three panels, same arms, same metrics:

* **variable** -- highly variable genes, as the pipeline currently selects them. Note that the
  default path computes its variance over a matrix stacking control AND perturbed cells, so it
  partly selects genes that respond. That is a mild leak of the kind of gene that moves; it
  inflates every arm and the floor alike rather than favouring one, but it makes the panel
  dependent on the thing being measured.
* **detectable** -- expressed above a floor and stable relative to that level, from CONTROL CELLS
  ONLY. Chosen for where a shift would be visible rather than for where the data wobbles, and
  independent of the perturbed populations by construction.
* **all** -- no selection. The honest control for both.

Each panel reports a detectability statistic alongside the metrics: the median across held-out
perturbations of (mean absolute effect / mean control standard deviation), over that panel's genes.
That is the quantity a panel is supposed to be optimising -- how large a shift is relative to the
noise it must be seen against -- so reporting it makes the comparison mechanistic rather than a
bake-off between three numbers.

    python scripts/compare_panels.py configs/data/two_stage.yaml --dataset kolf21j \
        --gene-features string64.npz --target-genes overlap.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import yaml

from geneflow.data.gene_lists import read_gene_list
from geneflow.data.loaders import load_populations
from geneflow.data.preprocessing import select_genes_by_detectability
from geneflow.data.registry import specs_from_config
from geneflow.evaluation.report import run_baselines, split_for_perturbations
from geneflow.models.predictor import PopulationData
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("compare_panels")


def _restrict(data: PopulationData, keep: list[str]) -> PopulationData:
    """The same populations over a subset of columns."""
    index = {gene: i for i, gene in enumerate(data.feature_names)}
    columns = np.array([index[gene] for gene in keep])
    return PopulationData(
        control={line: matrix[:, columns] for line, matrix in data.control.items()},
        perturbed={key: matrix[:, columns] for key, matrix in data.perturbed.items()},
        feature_names=list(keep),
        control_batch=data.control_batch,
        perturbed_batch=data.perturbed_batch,
    )


def _detectability(test: PopulationData, line: str) -> float:
    """Median over held-out perturbations of mean |effect| / mean control standard deviation.

    The ratio is the point. A panel of genes with large effects is worthless if those genes are
    also wildly variable in controls, and a panel of small but quiet genes can be better. Taking
    the median over perturbations rather than the mean keeps one enormous knockdown from deciding
    the figure for a whole panel.
    """
    control_spread = float(np.mean(test.control[line].std(axis=0)))
    if control_spread == 0:
        return float("nan")
    ratios = [
        float(np.abs(test.mean_effect(key)).mean()) / control_spread for key in test.experiments
    ]
    return float(np.median(ratios)) if ratios else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--gene-features", required=True)
    parser.add_argument("--target-genes", required=True)
    parser.add_argument("--kinds", nargs="+", default=["mean_effect", "linear", "bilinear"])
    parser.add_argument("--panel-size", type=int, default=4000)
    parser.add_argument("--min-mean", type=float, default=0.1)
    parser.add_argument("--max-cells-per-group", type=int, default=50)
    parser.add_argument("--n-cells", type=int, default=100)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    configure_logging()

    specs = [
        spec
        for spec in specs_from_config(yaml.safe_load(Path(args.config).read_text()))
        if spec.name == args.dataset
    ]
    if not specs:
        raise SystemExit(f"{args.config} declares no dataset named {args.dataset!r}")
    specs = [
        dataclasses.replace(
            spec,
            read=dataclasses.replace(spec.read, max_cells_per_group=args.max_cells_per_group),
        )
        for spec in specs
    ]
    data = load_populations(specs)[args.dataset]
    line = data.cell_lines[-1]
    logger.info("%s: %d genes before selection", line, len(data.feature_names))

    named = read_gene_list(args.target_genes)
    if named is None:
        raise SystemExit(f"{args.target_genes} holds no gene list")
    observed = {key.target_gene for key in data.perturbed if key.cell_line == line}
    test_genes = [gene for gene in named if gene in observed]

    # Panels are selected on the TRAINING side, so the split comes first. Selecting on everything
    # and then splitting would choose the panel partly on the genes being scored.
    train_full, _ = split_for_perturbations(data, line, test_genes)

    control = train_full.control[line]
    control_batch = (train_full.control_batch or {}).get(line)
    axis = list(data.feature_names)

    # The current path stacks controls AND perturbed into one matrix, which is the leak described
    # above -- but materialising it here killed a 256 GB job: 564,301 KOLF2.1J cells at 37,567
    # genes is 84 GiB for one copy, and np.vstack needs the sources and the destination at once.
    # The variance is accumulated in a streaming pass instead, which is numerically the same
    # quantity and never holds more than one population's block.
    def _mixture_variance() -> np.ndarray:
        """Per-gene variance over controls and perturbed cells, without stacking them.

        Welford's algorithm rather than sum-of-squares: the latter subtracts two large nearly
        equal numbers and loses precision exactly where expression is high, which is where the
        selection decides things.
        """
        count = 0
        mean = np.zeros(len(axis), dtype=np.float64)
        m2 = np.zeros(len(axis), dtype=np.float64)
        blocks = [control, *(train_full.perturbed[key] for key in train_full.experiments)]
        for block in blocks:
            if block.shape[0] == 0:
                continue
            block = np.asarray(block, dtype=np.float64)
            n = block.shape[0]
            block_mean = block.mean(axis=0)
            delta = block_mean - mean
            total = count + n
            mean = mean + delta * (n / total)
            m2 = m2 + block.var(axis=0) * n + (delta**2) * (count * n / total)
            count = total
        if count < 2:
            raise SystemExit("fewer than two training cells, so no variance can be computed")
        return m2 / (count - 1)

    variance = _mixture_variance()
    variable_panel = [
        str(axis[i]) for i in sorted(np.argsort(variance)[::-1][: args.panel_size])
    ]

    panels: dict[str, list[str]] = {
        "variable": variable_panel,
        "detectable": select_genes_by_detectability(
            control,
            n_top=args.panel_size,
            gene_names=axis,
            min_mean=args.min_mean,
            batches=control_batch,
        ),
        "all": axis,
    }
    shared = set(panels["variable"]) & set(panels["detectable"])
    print("\npanel sizes: " + ", ".join(f"{k} {len(v)}" for k, v in panels.items()))
    print(
        f"variable and detectable share {len(shared)} genes "
        f"({100 * len(shared) / args.panel_size:.0f}% of a {args.panel_size}-gene panel)"
    )

    with np.load(args.gene_features, allow_pickle=False) as handle:
        features = {
            str(gene): handle["emb"][row]
            for row, (gene, ok) in enumerate(zip(handle["genes"], handle["have"], strict=True))
            if ok
        }

    results: dict[str, dict] = {}
    for name, keep in panels.items():
        restricted = _restrict(data, keep)
        train, test = split_for_perturbations(restricted, line, test_genes)
        statistic = _detectability(test, line)
        print(f"\n######## panel {name}: {len(keep)} genes, detectability {statistic:.4f} ########")
        scored = run_baselines(
            train,
            test,
            line,
            cfg={"bilinear": {"fallback": "bias"}, "linear": {"fallback": "global"}},
            gene_features=features,
            kinds=tuple(args.kinds),
            target_genes=test_genes,
            n_cells=args.n_cells,
            seed=0,
        )
        results[name] = {
            "n_genes": len(keep),
            "detectability": statistic,
            "arms": {kind: dict(values) for kind, values in scored.items()},
        }

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
