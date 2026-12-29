#!/usr/bin/env python
"""Does a layer's contribution replicate across four independent within-line fits?

Dhruva's question, and it follows from the donor result: if pooling across lines only ever hurt,
the honest experiment is four separate within-line experiments rather than one pooled fit. A layer
effect that appears in one line and not the other three is a property of that line, or of its sample
size. A layer effect that appears in all four is the closest thing to a claim about biology this
benchmark can support.

For each of KOLF2.1J, H1, HCT116 and HEK293T: hold out genes from that line, fit on the rest of that
line and nothing else, refit the floor on that line, and score. Nothing crosses lines at any point.

Each line also gets its own **split-half ceiling** -- the effect from half of each held-out
perturbation's cells scored against the other half. A margin has to be read against the ceiling of
the line it was measured in, not against KOLF2.1J's: the Orion screens are deeper and H1 has about
300 perturbations, so their measurement noise is not the same quantity at all. A margin that looks
large in one line and small in another may just be two different ceilings.

Row counts and held-out counts print beside every number, because a layer effect that appears only
where rows are plentiful is a sample-size effect wearing a layer's name.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
from pathlib import Path

import numpy as np
import yaml

from geneflow.data.gene_lists import read_gene_list
from geneflow.data.harmonise import GeneSpacePolicy, build_gene_space
from geneflow.data.loaders import dataset_feature_axis, load_populations
from geneflow.data.multi import merge_populations
from geneflow.data.registry import specs_from_config
from geneflow.models.predictor import PopulationData, resample
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("within_line")


def _only(data: PopulationData, line: str, keys: list) -> PopulationData:
    """One line's populations over the given perturbations, and nothing else.

    The control dict is narrowed too. Leaving every line's controls in would let a per-line floor
    silently fall back to another line's mean where a key was missing, which is exactly the
    cross-line contamination this experiment exists to exclude.
    """
    return PopulationData(
        control={line: data.control[line]},
        perturbed={key: data.perturbed[key] for key in keys},
        feature_names=list(data.feature_names),
        control_batch=(
            {line: data.control_batch[line]}
            if data.control_batch and line in data.control_batch
            else None
        ),
        perturbed_batch=(
            {key: data.perturbed_batch[key] for key in keys if key in data.perturbed_batch}
            if data.perturbed_batch
            else None
        ),
    )


def _split_half_ceiling(
    test: PopulationData, line: str, n_cells: int, seed: int
) -> dict[str, float]:
    """This line's own measurement reproducibility: half the cells against the other half.

    No prediction can beat this, so it is the ceiling every margin in this line must be read
    against. Returns the same metric names the arms report, so the two sit in one table.
    """
    from geneflow.evaluation.report import score_context

    rng = np.random.default_rng(seed)
    control = np.asarray(test.control[line], np.float32)
    control_mean = control.mean(axis=0)
    predicted: dict[str, np.ndarray] = {}
    observed: dict[str, np.ndarray] = {}
    for key in sorted(test.perturbed, key=str):
        cells = np.asarray(test.perturbed[key], np.float32)
        if cells.shape[0] < 4:  # two per half, or a "mean" is one cell
            continue
        order = rng.permutation(cells.shape[0])
        cut = cells.shape[0] // 2
        effect = cells[order[:cut]].mean(axis=0) - control_mean
        predicted[key.target_gene] = (resample(control, n_cells, rng) + effect).astype(np.float32)
        observed[key.target_gene] = cells[order[cut:]]
    if len(predicted) < 2:
        return {}
    scores = score_context(
        predicted, observed, control, feature_names=list(test.feature_names), seed=seed
    )
    return {k: float(v) for k, v in scores.items()}


def read_layer(path: str) -> dict[str, np.ndarray]:
    """Read one layer file into ``gene -> vector``, honouring the ``have`` mask.

    Each stored array is fetched EXACTLY ONCE. ``np.load`` on an .npz is lazy: subscripting the
    handle decompresses the whole array and returns a fresh copy every time, so indexing
    ``handle["emb"]`` inside the comprehension decompressed an 18,500-row matrix once per gene.
    Another thread measured that at 2,808x slower than reading once on a 4,000-row stand-in, and
    lost three jobs to the memory it costs. The behaviour is identical either way; only the cost
    differs, which is why it went unnoticed.
    """
    with np.load(path, allow_pickle=False) as handle:
        vectors, genes, have = handle["emb"], handle["genes"], handle["have"]
        return {
            str(gene): vectors[row]
            for row, (gene, ok) in enumerate(zip(genes, have, strict=True))
            if ok
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--lines", nargs="+", required=True, help="context:line, one per fit")
    parser.add_argument("--layers", nargs="+", required=True, help="NAME=PATH")
    parser.add_argument("--kinds", nargs="+", default=["mean_effect", "linear", "bilinear"])
    parser.add_argument("--held-out-fraction", type=float, default=0.2)
    parser.add_argument("--max-held-out", type=int, default=250)
    parser.add_argument("--max-cells-per-group", type=int, default=50)
    parser.add_argument("--n-cells", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument(
        "--gene-space",
        default=None,
        help="a JSON gene list to restrict the axis to, instead of the datasets' intersection. "
        "Both earlier runs of this comparison were OOM-killed at the full axis.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    configure_logging()

    from geneflow.evaluation.report import run_baselines

    specs = [
        dataclasses.replace(
            spec,
            read=dataclasses.replace(spec.read, max_cells_per_group=args.max_cells_per_group),
        )
        for spec in specs_from_config(yaml.safe_load(Path(args.config).read_text()))
    ]
    gene_space = list(
        build_gene_space(
            {spec.name: dataset_feature_axis(spec) for spec in specs},
            policy=GeneSpacePolicy.INTERSECTION,
        ).genes
    )
    if args.gene_space:
        requested = read_gene_list(args.gene_space)
        available = set(gene_space)
        gene_space = [gene for gene in requested if gene in available]
        if not gene_space:
            raise SystemExit(
                f"none of {args.gene_space}'s {len(requested)} genes are in the shared axis"
            )
        logger.info(
            "gene axis restricted to %d of %s's %d genes",
            len(gene_space),
            args.gene_space,
            len(requested),
        )
    logger.info("gene axis: %d genes", len(gene_space))
    data = merge_populations(load_populations(specs, gene_space=gene_space), specs)

    layers: dict[str, dict[str, np.ndarray]] = {}
    for item in args.layers:
        if "=" not in item:
            raise SystemExit(f"--layers takes NAME=PATH, got {item!r}")
        name, _, path = item.partition("=")
        layers[name] = read_layer(path)

    results: dict[str, dict] = {}
    for line in args.lines:
        keys = sorted((k for k in data.perturbed if k.cell_line == line), key=lambda k: str(k))
        if len(keys) < 20:
            print(f"\n!!!! {line}: only {len(keys)} perturbations, skipping")
            continue

        # Held out within the line, drawn once and shared by every layer, so the layers differ only
        # in their features and not in which genes they were asked about.
        n_held = min(args.max_held_out, max(2, int(len(keys) * args.held_out_fraction)))
        picked = np.random.default_rng(args.seed).choice(len(keys), size=n_held, replace=False)
        held = {keys[i] for i in picked}
        train = _only(data, line, [k for k in keys if k not in held])
        test = _only(data, line, sorted(held, key=str))

        ceiling = _split_half_ceiling(test, line, args.n_cells, args.seed)
        print(
            f"\n================ {line}: {len(train.perturbed)} training rows, "
            f"{len(test.perturbed)} held out ================"
        )
        if ceiling:
            print(
                f"  split-half ceiling for THIS line: delta_pearson="
                f"{ceiling.get('delta_pearson', float('nan')):.4f} "
                f"discrimination={ceiling.get('pert_discrimination', float('nan')):.4f}"
            )
        results[line] = {
            "n_train": float(len(train.perturbed)),
            "n_held_out": float(len(test.perturbed)),
            "split_half_ceiling": ceiling,
            "layers": {},
        }

        for name, features in layers.items():
            covered = sum(1 for k in test.perturbed if k.target_gene in features)
            print(f"  ---- {name}: {covered} of {len(test.perturbed)} held-out genes covered ----")
            scored = run_baselines(
                train,
                test,
                line,
                cfg={
                    "bilinear": {"fallback": "bias"},
                    "linear": {"fallback": "global"},
                    "mean_effect": {"per_line": True},
                },
                gene_features=features,
                kinds=tuple(args.kinds),
                target_genes=sorted(k.target_gene for k in test.perturbed),
                n_cells=args.n_cells,
                top_k=args.top_k,
                seed=args.seed,
            )
            results[line]["layers"][name] = {
                "genes_covered": float(covered),
                "arms": {kind: dict(values) for kind, values in scored.items()},
            }
            del scored
            gc.collect()
            if args.out:  # written per layer, so a later failure keeps the finished rows
                Path(args.out).write_text(json.dumps(results, indent=2))

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
