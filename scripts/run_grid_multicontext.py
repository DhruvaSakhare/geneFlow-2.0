#!/usr/bin/env python
"""The layer grid fitted ACROSS contexts, which is what adding X-Atlas is for.

The five-context grid fitted every arm on KOLF2.1J's own training perturbations, so adding donor
lines would not have moved it at all. That is the point of this script: the knowledge-to-effect map
is fitted on every context's perturbations at once, so the number of distinct genes it is fitted on
goes from the 2,598 the five contexts share to something near X-Atlas's genome-wide coverage.

That number is the covariate the whole experiment turns on, so it is printed per run rather than
assumed. The five-context grid found a constant mean-shift matching every informed arm on every
mean-based metric; if that is a statement about having too few training genes, this is where it
changes, and if it does not change here then it is a statement about the layers.

Two things this deliberately does differently from scripts/run_baselines.py:

**The training side keeps every cell line.** `split_for_perturbations` restricts training to one
line, which is right for the within-line question and wrong for this one. Here the held-out genes
are removed from EVERY context, not only from the scored one -- otherwise X-Atlas, which perturbs
272 of the 303, would hand the model the answer under another line's name.

**The floor is refitted here rather than carried over.** With more contexts the mean effect is
estimated from different data, so a seven-context arm compared against the five-context floor would
show the baseline moving and read as the layers improving.

    python scripts/run_grid_multicontext.py configs/data/seven_context.yaml \
        --score-context kolf21j:KOLF2.1J --target-genes overlap.json \
        --layers string=a.npz go=b.npz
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
from geneflow.data.loaders import load_populations
from geneflow.data.multi import merge_populations
from geneflow.data.registry import specs_from_config
from geneflow.models.predictor import PopulationData
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("run_grid_multicontext")


def _split(
    data: PopulationData, score_line: str, held_out: set[str]
) -> tuple[PopulationData, PopulationData]:
    """Train on every context, test on one line's held-out genes.

    The held-out genes are dropped from EVERY cell line. Removing them only from the scored line
    would leave X-Atlas supplying 272 of the 303 under a different line's name, which is not a
    leak the metrics could ever reveal -- the model would simply look as though cross-line transfer
    worked.
    """
    train_perturbed = {
        key: array
        for key, array in data.perturbed.items()
        if key.target_gene not in held_out
    }
    test_perturbed = {
        key: array
        for key, array in data.perturbed.items()
        if key.cell_line == score_line and key.target_gene in held_out
    }
    if not test_perturbed:
        raise SystemExit(f"{score_line!r} has no held-out gene among those named")
    if not train_perturbed:
        raise SystemExit("holding those genes out of every line leaves nothing to train on")

    train = PopulationData(
        control=dict(data.control),
        perturbed=train_perturbed,
        feature_names=data.feature_names,
    )
    test = PopulationData(
        control={score_line: data.control[score_line]},
        perturbed=test_perturbed,
        feature_names=data.feature_names,
    )
    return train, test


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--score-context", required=True, help="the context whose genes are scored")
    parser.add_argument("--target-genes", required=True)
    parser.add_argument("--layers", nargs="+", required=True, metavar="NAME=PATH")
    parser.add_argument("--kinds", nargs="+", default=["mean_effect", "linear", "bilinear"])
    parser.add_argument("--max-cells-per-group", type=int, default=50)
    parser.add_argument("--n-cells", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    configure_logging()

    specs = specs_from_config(yaml.safe_load(Path(args.config).read_text()))
    specs = [
        dataclasses.replace(
            spec,
            read=dataclasses.replace(spec.read, max_cells_per_group=args.max_cells_per_group),
        )
        for spec in specs
    ]

    # One gene space for every dataset, or the merged matrices are not comparable column by
    # column. build_gene_space takes per-dataset gene lists rather than specs, and
    # dataset_feature_axis is what reads each dataset's var -- the same pair
    # geneflow.evaluation.evaluate._shared_axis uses, rather than a third spelling of it.
    from geneflow.data.loaders import dataset_feature_axis

    gene_space = list(
        build_gene_space(
            {spec.name: dataset_feature_axis(spec) for spec in specs},
            policy=GeneSpacePolicy.INTERSECTION,
        ).genes
    )
    logger.info("gene axis: %d genes across %d datasets", len(gene_space), len(specs))

    populations = load_populations(specs, gene_space=gene_space)
    data = merge_populations(populations, specs)
    logger.info(
        "merged: %d contexts, %d perturbed populations",
        len(data.cell_lines),
        len(data.perturbed),
    )

    named = read_gene_list(args.target_genes)
    if named is None:
        raise SystemExit(f"{args.target_genes} holds no gene list")
    score_line = args.score_context
    observed = {key.target_gene for key in data.perturbed if key.cell_line == score_line}
    held_out = {gene for gene in named if gene in observed}
    logger.info(
        "%s: %d of %d named genes are perturbed here", score_line, len(held_out), len(named)
    )

    train, test = _split(data, score_line, held_out)

    # The covariate the experiment turns on. Printed, not assumed.
    train_genes = {key.target_gene for key in train.perturbed}
    per_line = {
        line: len({k.target_gene for k in train.perturbed if k.cell_line == line})
        for line in sorted({k.cell_line for k in train.perturbed})
    }
    print(f"\n=== {args.config} ===")
    print(f"distinct training genes: {len(train_genes)}")
    for line, count in per_line.items():
        print(f"  {line:28s} {count:6d}")
    print(f"scored on {len(test.perturbed)} held-out genes of {score_line}")

    from geneflow.evaluation.report import run_baselines as score_arms

    results: dict[str, dict[str, dict[str, float]]] = {}
    for item in args.layers:
        if "=" not in item:
            raise SystemExit(f"--layers takes NAME=PATH, got {item!r}")
        name, _, path = item.partition("=")
        with np.load(path, allow_pickle=False) as handle:
            features = {
                str(gene): handle["emb"][row]
                for row, (gene, ok) in enumerate(
                    zip(handle["genes"], handle["have"], strict=True)
                )
                if ok
            }
        covered = sum(1 for key in test.perturbed if key.target_gene in features)
        print(
            f"\n######## {name}: {covered} of {len(test.perturbed)} scored genes covered ########"
        )

        scored = score_arms(
            train,
            test,
            score_line,
            cfg={
                "bilinear": {"fallback": "bias"},
                "linear": {"fallback": "global"},
                # per_line is ESSENTIAL here and was wrong without it. Fitted across seven
                # contexts, a global mean effect averages KOLF2.1J's responses together with six
                # other lines', so it becomes a worse predictor of KOLF2.1J specifically -- and the
                # informed arms appear to pull ahead of a floor that merely got worse. The
                # per-line variant uses the scored line's own mean, which is the comparison the
                # five-context grid actually made.
                "mean_effect": {"per_line": True},
            },
            gene_features=features,
            kinds=tuple(args.kinds),
            target_genes=sorted(key.target_gene for key in test.perturbed),
            n_cells=args.n_cells,
            top_k=args.top_k,
            seed=0,
        )
        results[name] = {
            kind: dict(values) for kind, values in scored.items()  # type: ignore[union-attr]
        }
        results[name]["_meta"] = {
            "genes_covered": float(covered),
            "distinct_training_genes": float(len(train_genes)),
        }

        # Each layer's arms build predicted populations of 23,650 cells at the full 37,567-gene
        # axis -- about 3.5 GiB apiece, three arms per layer -- and nothing dropped them between
        # layers. A six-layer grid at 256 GB died after three. The scores are small dicts, so
        # only the frames need to go, and the write below happens per layer rather than at the end
        # so a later OOM cannot take the completed rows with it.
        del scored, features
        gc.collect()
        if args.out:
            Path(args.out).write_text(json.dumps(results, indent=2))

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
