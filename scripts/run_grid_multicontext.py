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

    # The batch labels MUST come through. Without them PopulationData.mean_effect falls back to a
    # pooled difference, silently -- the loader still logs "effects will be computed within batch",
    # because at load time they were there, and this function dropped them one step later. Every
    # grid number produced before this was fixed was a pooled difference, and the diagnostic that
    # caught it reported "236 with none" where it should have reported 3 or 90.
    if data.control_batch and score_line not in data.control_batch:
        raise SystemExit(
            f"{score_line!r} has control cells but no control batch labels, while other contexts "
            f"have them ({sorted(data.control_batch)[:3]}). That is a key mismatch between "
            "control and control_batch, not a configuration choice: scoring would fall back to a "
            "pooled difference without saying so."
        )
    train = PopulationData(
        control=dict(data.control),
        perturbed=train_perturbed,
        feature_names=data.feature_names,
        control_batch=dict(data.control_batch) if data.control_batch else None,
        perturbed_batch=(
            {key: data.perturbed_batch[key] for key in train_perturbed
             if key in data.perturbed_batch}
            if data.perturbed_batch
            else None
        ),
    )
    test = PopulationData(
        control={score_line: data.control[score_line]},
        perturbed=test_perturbed,
        feature_names=data.feature_names,
        control_batch=(
            {score_line: data.control_batch[score_line]} if data.control_batch else None
        ),
        perturbed_batch=(
            {key: data.perturbed_batch[key] for key in test_perturbed
             if key in data.perturbed_batch}
            if data.perturbed_batch
            else None
        ),
    )
    return train, test


def _training_folds(train: PopulationData, n_folds: int, seed: int) -> list[PopulationData]:
    """``n_folds`` fits, each leaving out a different fifth of the TRAINING perturbations.

    The held-out 236 are never folded -- they stay fixed, or the numbers stop being comparable with
    everything measured before. What varies is which training genes the arm got to learn from, and
    the spread across folds is the uncertainty on a score that has so far been reported from a
    single fit. A margin of 0.002 with no spread beside it cannot be called a result.

    Folding by perturbation rather than by cell: the fit's unit is the perturbation, so leaving out
    cells would change the noise on each row without changing how many rows there are.
    """
    keys = sorted(train.perturbed, key=str)
    assignment = np.random.default_rng(seed).permutation(len(keys)) % n_folds
    folds: list[PopulationData] = []
    for fold in range(n_folds):
        kept = [key for key, slot in zip(keys, assignment, strict=True) if slot != fold]
        folds.append(
            PopulationData(
                control=train.control,
                perturbed={key: train.perturbed[key] for key in kept},
                feature_names=list(train.feature_names),
                control_batch=train.control_batch,
                perturbed_batch=train.perturbed_batch,
            )
        )
    return folds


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
    parser.add_argument(
        "--gene-space",
        default=None,
        help="a JSON gene list to restrict the axis to. Without it the axis is the intersection "
        "over the config's datasets -- which for a SINGLE-dataset config is that dataset's whole "
        "var, so a one-line config is six times WIDER than a seven-context one, not narrower. "
        "Four jobs were OOM-killed learning that.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=0,
        help="refit this many times, each leaving out a different share of the TRAINING "
        "perturbations, and report the spread. The held-out genes stay fixed.",
    )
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
    if args.gene_space:
        requested = read_gene_list(args.gene_space)
        if not requested:
            raise SystemExit(f"{args.gene_space} holds no gene list")
        available = set(gene_space)
        gene_space = [gene for gene in requested if gene in available]
        missing = len(requested) - len(gene_space)
        if not gene_space:
            raise SystemExit(
                f"none of {args.gene_space}'s {len(requested)} genes are in the datasets' shared "
                "axis, so there would be nothing to score on"
            )
        logger.info(
            "gene axis restricted to %d of %s's %d genes (%d not in the shared axis)",
            len(gene_space),
            args.gene_space,
            len(requested),
            missing,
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

    # How many batches actually contribute to each scored effect. Declaring a batch column is not
    # the same as using it: effect_per_batch skips any batch with no control cells, and the control
    # population is capped like every other group -- so a column with 90 values and 50 control cells
    # can end up differencing against a handful of batches, or one, while the log still says "batch
    # labels available". A channel-versus-batch comparison that moved nothing prompted this.
    used = [
        0 if (per := test.effect_per_batch(key)) is None else len(per)
        for key in test.perturbed
    ]
    if used:
        counts = np.asarray(used)
        print(
            f"batches contributing per scored effect: median {int(np.median(counts))}, "
            f"min {counts.min()}, max {counts.max()}, "
            f"{int((counts == 0).sum())} with none (pooled difference)"
        )
        controls = (test.control_batch or {}).get(score_line)
        if controls is not None:
            print(
                f"  {len(np.unique(controls))} distinct batches among "
                f"{len(controls)} control cells of {score_line}"
            )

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

        arm_cfg = {
                "bilinear": {"fallback": "bias"},
                "linear": {"fallback": "global"},
                # per_line is ESSENTIAL here and was wrong without it. Fitted across seven
                # contexts, a global mean effect averages KOLF2.1J's responses together with six
                # other lines', so it becomes a worse predictor of KOLF2.1J specifically -- and the
                # informed arms appear to pull ahead of a floor that merely got worse. The
                # per-line variant uses the scored line's own mean, which is the comparison the
                # five-context grid actually made.
                "mean_effect": {"per_line": True},
        }
        scored = score_arms(
            train,
            test,
            score_line,
            cfg=arm_cfg,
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

        if args.folds > 1:
            # Refit on each fold and report the spread. Printed as it goes, because the whole
            # point is the uncertainty and a job killed on the last fold should still leave the
            # earlier ones readable.
            per_fold: dict[str, list[float]] = {}
            for index, fold_train in enumerate(_training_folds(train, args.folds, seed=0)):
                fold_scores = score_arms(
                    fold_train,
                    test,
                    score_line,
                    cfg=arm_cfg,
                    gene_features=features,
                    kinds=tuple(args.kinds),
                    target_genes=sorted(key.target_gene for key in test.perturbed),
                    n_cells=args.n_cells,
                    top_k=args.top_k,
                    seed=0,
                )
                for kind, values in fold_scores.items():  # type: ignore[union-attr]
                    for metric, value in dict(values).items():
                        per_fold.setdefault(f"{kind}.{metric}", []).append(float(value))
                print(f"  fold {index + 1} of {args.folds} done")
                del fold_scores, fold_train
                gc.collect()

            spread = {}
            for metric, values in sorted(per_fold.items()):
                array = np.asarray(values, dtype=np.float64)
                spread[metric] = {
                    "mean": float(array.mean()),
                    "sd": float(array.std(ddof=1)) if array.size > 1 else 0.0,
                    "min": float(array.min()),
                    "max": float(array.max()),
                    "n_folds": float(array.size),
                }
                if metric.endswith(("delta_pearson", "pert_discrimination")):
                    print(
                        f"  {metric:<42} {array.mean():.4f} +/- {array.std(ddof=1):.4f} "
                        f"[{array.min():.4f}, {array.max():.4f}]"
                    )
            results[name]["_folds"] = spread  # type: ignore[assignment]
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
