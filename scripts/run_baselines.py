#!/usr/bin/env python
"""Run the baselines on real data and print what they score.

This is the first real end-to-end signal this project has: a dataset config, the loader, a split,
the baselines, and a score table, with no model and no GPU involved. Run it before anything is
trained, because a trained model that does not beat these numbers has not earned its compute.

Usage, from the repository root or from the synced tree on the cluster::

    python scripts/run_baselines.py configs/data/replogle_2022.yaml
    python scripts/run_baselines.py configs/data/replogle_2022.yaml --held-out RPE1
    python scripts/run_baselines.py configs/data/kolf21j_atlas.yaml --max-perturbations 200
    python scripts/run_baselines.py configs/data/*.yaml --summary-only

``--summary-only`` loads nothing but ``obs`` and reports, per context, the cell count *and* the
number of usable perturbations. Those are different quantities and they drive different things:
cell count governs how well a model fits that context's expression distribution, while
perturbation count governs how much it learns about genes, which is the part that transfers. It
is worth looking at both before deciding how to weight the datasets against each other.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:  # running from a checkout without an install
    sys.path.insert(0, str(REPO_ROOT / "src"))

from geneflow.baselines.factory import BASELINE_KINDS  # noqa: E402
from geneflow.data.loaders import dataset_feature_axis, load_population, read_h5ad_obs  # noqa: E402
from geneflow.data.registry import DatasetSpec, specs_from_config  # noqa: E402
from geneflow.evaluation.report import (  # noqa: E402
    dataset_summary,
    format_scores,
    format_summary,
    run_baselines,
    split_for_context,
    split_for_perturbations,
)
from geneflow.utils.logging import configure_logging, get_logger  # noqa: E402

logger = get_logger("run_baselines")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+", type=Path, help="dataset config YAML(s)")
    parser.add_argument(
        "--held-out",
        default=None,
        help="context to hold out; defaults to the last one in the config",
    )
    parser.add_argument(
        "--kinds",
        nargs="+",
        default=list(BASELINE_KINDS),
        help=f"which baselines to run (default: all of {list(BASELINE_KINDS)})",
    )
    parser.add_argument(
        "--max-perturbations",
        type=int,
        default=None,
        help="score only this many held-out perturbations, for a first cheap pass",
    )
    parser.add_argument(
        "--max-cells-per-group",
        type=int,
        default=None,
        help="override the config's per-perturbation cell cap",
    )
    parser.add_argument(
        "--n-cells",
        type=int,
        default=None,
        help=(
            "cells to predict per perturbation. The default matches the control population, "
            "which at a 3,000-cell control pool means 300 perturbations x 3,000 = 900,000 "
            "predicted cells against some 17,000 observed: dozens of gigabytes to hold and a "
            "population distance computed between wildly mismatched sample sizes. Set it near "
            "the observed depth, and at or above cell-eval2's 50-cell floor."
        ),
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=None,
        help=(
            "run only these datasets from the config(s), by name. A config declaring several "
            "under 'datasets:' — configs/data/two_stage.yaml does, so both training stages share "
            "one gene axis — would otherwise score every one of them. Naming one is how the "
            "baselines get run against exactly the data layer the training uses, units included, "
            "rather than against a near-copy that drifts from it."
        ),
    )
    parser.add_argument(
        "--gene-features",
        type=Path,
        default=None,
        help=(
            "a conditioning asset holding {gene: vector}, e.g. the STRING/SPACE embeddings at "
            "derived/string64.npz. Without it the nearest-neighbour baseline falls back to "
            "similarity between observed effect vectors, which cannot place a gene that was "
            "never perturbed in training — on a held-out-perturbation split it then degrades to "
            "the additive baseline exactly, which is what the identical columns in the first "
            "KOLF2.1J table were. With it, the baseline becomes the real floor for the "
            "gene-knowledge conditioning: the same information, used as a lookup, no model."
        ),
    )
    parser.add_argument(
        "--target-genes",
        type=Path,
        default=None,
        help=(
            "a .json list of perturbations to score, instead of a sample. Use it to put a "
            "baseline on exactly the genes a model was scored on — a baseline measured over a "
            "different set is not a comparison."
        ),
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=None,
        help=(
            "bilinear only: columns of the effect basis. SLIM's published default is 10, but the "
            "rank is a bottleneck on the whole model and what works for their pseudobulk target "
            "need not work for ours, so it is a knob rather than a constant."
        ),
    )
    parser.add_argument(
        "--fallback",
        choices=("error", "bias"),
        default="error",
        help=(
            "what the bilinear model does with a gene its embedding does not cover. 'error' "
            "(default) refuses it, so every scored gene was really predicted; 'bias' returns the "
            "training-mean effect, as SLIM does. Numbers from the two must not be put in the same "
            "table: one is a score over covered genes, the other mixes prediction with fallback."
        ),
    )
    parser.add_argument(
        "--hgnc",
        type=Path,
        default=None,
        help=(
            "hgnc_complete_set.txt, to map current gene symbols onto the older ones an embedding "
            "was built from. Without it a renamed gene silently loses its knowledge vector and "
            "its conditioning token is masked; with it, STRING coverage of the 303 held-out "
            "genes goes from 255 to 288."
        ),
    )
    parser.add_argument("--top-k", type=int, default=100, help="genes per DE overlap")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="report cells and usable perturbations per context, and score nothing",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="write the scores here as JSON as well"
    )
    return parser.parse_args(argv)


def _specs(paths: list[Path], only: list[str] | None = None) -> list[DatasetSpec]:
    specs: list[DatasetSpec] = []
    for path in paths:
        specs.extend(specs_from_config(yaml.safe_load(path.read_text())))
    if only:
        wanted = set(only)
        kept = [spec for spec in specs if spec.name in wanted]
        missing = wanted - {spec.name for spec in specs}
        if missing:
            raise SystemExit(
                f"--dataset names {sorted(missing)}, which the config does not declare; it has "
                f"{sorted(spec.name for spec in specs)}"
            )
        return kept
    return specs


def _genes_to_read(spec: DatasetSpec, args: argparse.Namespace) -> list[str] | None:
    """Which perturbations to read off disk, or ``None`` for all of them.

    ``--max-perturbations`` used to trim only the scoring, which is no help on the atlas: at 50
    cells a group its 11,687 perturbations are 584,251 cells, and 584,251 x 37,567 in float32 is
    88 GB. Job 31141235 was killed exactly there. ``obs`` is read first instead — cheap, it is one
    column — and the sample is chosen before any of ``X`` is touched.

    The sample has to cover both sides: the additive and nearest-neighbour baselines are fitted on
    the training perturbations, so reading only the held-out tenth would leave them nothing. The
    cap is applied to the whole set, and the usual 90/10 split then happens inside it.
    """
    named = _named_genes(getattr(args, "target_genes", None))
    if named is not None:
        # The named set has to be read, and so does a training side for the baselines that fit
        # one: reading only the scored genes would leave additive and nearest-neighbour nothing to
        # fit on, and they would score as the control mean.
        column = spec.obs_keys.target_gene
        present: set[str] = set()
        for context in spec.contexts:
            for path in spec.paths_for(context):
                resolved = path if path.is_absolute() else spec.root / path
                if resolved.exists():
                    values = read_h5ad_obs(resolved, columns=[column])[column].astype(str)
                    present |= set(values) - {str(spec.control_label)}
        scored = [gene for gene in named if gene in present]
        others = sorted(present - set(scored))
        budget = max(len(scored) * 2, 600)
        wanted = sorted({*scored, *others[:budget]})
        logger.info(
            "%s: reading %d named genes plus %d others to fit on, of %d present",
            spec.name,
            len(scored),
            len(wanted) - len(scored),
            len(present),
        )
        return wanted
    if not args.max_perturbations or not spec.is_single_context:
        # A multi-context dataset is split by context, not by perturbation: every context's
        # perturbations are wanted, and the per-group cap already bounds the read.
        return None

    column = spec.obs_keys.target_gene
    genes: set[str] = set()
    for context in spec.contexts:
        for path in spec.paths_for(context):
            resolved = path if path.is_absolute() else spec.root / path
            if resolved.exists():
                values = read_h5ad_obs(resolved, columns=[column])[column].astype(str)
                genes |= set(values) - {str(spec.control_label)}
    # Three times the scored sample: enough that the 90/10 split still leaves a training side
    # about twice the size of the scored one, and small enough to hold. At the atlas's 37,567
    # genes and 50 cells a group, 900 perturbations is 45,000 x 37,567 in float32, about 6.8 GB;
    # 3,000 would be 22 GB before the baselines copy anything.
    wanted = sorted(genes)[: args.max_perturbations * 3]
    logger.info(
        "%s: reading %d of %d perturbations (plus all controls)",
        spec.name,
        len(wanted),
        len(genes),
    )
    return wanted


def _named_genes(path: Path | None) -> list[str] | None:
    """A gene list read from JSON, or None. Accepts a bare list or the usual keyed objects."""
    if path is None:
        return None
    payload = json.loads(path.read_text())
    if isinstance(payload, dict):
        for key in ("genes", "perturbations", "novel_usable"):
            if key in payload:
                payload = payload[key]
                break
    genes = [str(gene) for gene in payload]
    if not genes:
        raise ValueError(f"{path} carries no gene names")
    return genes


def _gene_features(path: Path | None) -> dict[str, np.ndarray] | None:
    """``{gene: vector}`` from a SPACE/STRING embedding file, or ``None``.

    Read through :class:`~geneflow.conditioning.text_embedding.SPACEEmbedding` rather than with
    ``np.load`` so that this and the conditioning layer agree on the file's layout — including
    the boolean ``have`` mask, which marks the 287 of 18,533 rows that carry no embedding.
    """
    if path is None:
        return None
    if not path.exists():
        raise SystemExit(f"--gene-features {path} does not exist")

    from geneflow.conditioning.gene_knowledge import SPACEEmbedding

    with np.load(path, allow_pickle=False) as handle:
        dim = int(handle["emb"].shape[1])
    features = SPACEEmbedding(embeddings=path, dim=dim).load().as_mapping()
    logger.info("gene features: %d genes from %s", len(features), path)
    return features


def _resolve_symbols(
    features: dict[str, np.ndarray] | None,
    genes: Sequence[str],
    hgnc: Path | None,
) -> dict[str, np.ndarray] | None:
    """Re-key ``features`` so current HGNC symbols find vectors filed under older ones.

    Without this, 48 of the 303 held-out KOLF2.1J genes had no STRING vector and their
    conditioning token was masked -- for geneFlow and for the baselines alike, so a sixth of the
    set was testing the fallback rather than the gene knowledge. Resolving recovers 33 of them and
    refuses 1 as ambiguous, taking coverage to 288 of 303.
    """
    if features is None or hgnc is None:
        return features
    from geneflow.conditioning.symbols import SymbolResolver, remap_features

    resolver = SymbolResolver.from_hgnc(hgnc)
    remapped, resolution = remap_features(features, genes, resolver)
    logger.info("gene-feature coverage of the scored genes: %s", resolution.summary())
    return remapped


def _load(spec: DatasetSpec, args: argparse.Namespace):
    read = spec.read
    if args.max_cells_per_group is not None:
        read = type(read)(
            chunk_size=read.chunk_size,
            max_cells_per_group=args.max_cells_per_group,
            max_control_cells=read.max_control_cells,
            min_cells_per_group=read.min_cells_per_group,
        )

    # Contexts do not agree on their gene list — Replogle's RPE1 carries 8,749 genes and the
    # K562 essential screen 8,563 — so they are reindexed onto the intersection before anything
    # is compared. Without this the loader refuses, correctly: matrices whose columns mean
    # different genes cannot be scored against each other.
    axis = dataset_feature_axis(spec)
    logger.info("loading %s from %s on %d shared genes", spec.name, spec.root, len(axis))
    return load_population(
        spec,
        read=read,
        gene_space=axis,
        shuffle_seed=args.seed,
        target_genes=_genes_to_read(spec, args),
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging()

    features = _gene_features(args.gene_features)
    # Resolve the scored genes' symbols onto the embedding's vintage before anything reads it, so
    # every model in the run sees the same coverage. Only the named held-out genes are resolved:
    # those are what the table reports, and coverage of genes nobody scores is not interesting.
    named_for_symbols = _named_genes(getattr(args, "target_genes", None))
    if named_for_symbols:
        features = _resolve_symbols(features, named_for_symbols, args.hgnc)
    # Feature similarity only when the asset is actually there, so the flag's absence keeps the
    # old behaviour rather than failing the run.
    baseline_cfg: dict[str, dict[str, object]] = {"bilinear": {"fallback": args.fallback}}
    if args.rank is not None:
        baseline_cfg["bilinear"]["rank"] = args.rank
    if features is not None:
        baseline_cfg["nearest_neighbour"] = {"similarity": "features"}

    everything: dict[str, dict[str, dict[str, float]]] = {}
    for spec in _specs(args.configs, args.dataset):
        data = _load(spec, args)
        summaries = dataset_summary(data)
        print(f"\n=== {spec.name} ({spec.normalisation.units}) ===")
        print(format_summary(summaries))
        if args.summary_only:
            continue

        if spec.is_single_context:
            # One context, so the question is a held-out perturbation rather than a held-out line.
            cell_line = data.cell_lines[0]
            genes = sorted(
                {key.target_gene for key in data.perturbed if key.cell_line == cell_line}
            )
            named_held_out = _named_genes(args.target_genes)
            if named_held_out is not None:
                # Hold out exactly the named set, so the baseline answers the same question the
                # model was asked. The default below takes the last tenth of the gene names
                # alphabetically, which is a different and easier set: it is drawn from genes the
                # public lines may well perturb, whereas the named set is chosen because none of
                # them does. Comparing a model on one to a baseline on the other is not a
                # comparison, and nothing in the output would say so.
                present = set(genes)
                test_genes = [gene for gene in named_held_out if gene in present]
                if not test_genes:
                    raise ValueError(
                        f"none of the {len(named_held_out)} named genes is perturbed in "
                        f"{cell_line}; there is nothing to hold out"
                    )
                logger.info(
                    "%s: holding out the %d named genes present of %d asked for",
                    spec.name,
                    len(test_genes),
                    len(named_held_out),
                )
            else:
                n_test = max(1, len(genes) // 10)
                test_genes = genes[-n_test:]
                if args.max_perturbations:
                    test_genes = test_genes[: args.max_perturbations]
            train, test = split_for_perturbations(data, cell_line, test_genes)
            logger.info(
                "%s: holding out %d of %d perturbations in %s",
                spec.name,
                len(test_genes),
                len(genes),
                cell_line,
            )
            target_genes = test_genes if named_held_out is not None else None
        else:
            cell_line = args.held_out or data.cell_lines[-1]
            train, test = split_for_context(data, cell_line)
            target_genes = sorted(
                {key.target_gene for key in test.perturbed if key.cell_line == cell_line}
            )
            named_scored = _named_genes(args.target_genes)
            if named_scored is not None:
                # Score exactly these, whatever the split drew.
                keep = set(named_scored)
                target_genes = [gene for gene in target_genes if gene in keep]
                logger.info(
                    "%s: scoring %d of the %d named genes present in the held-out side",
                    spec.name,
                    len(target_genes),
                    len(named_scored),
                )
            elif args.max_perturbations:
                target_genes = target_genes[: args.max_perturbations]
            logger.info("%s: holding out context %s", spec.name, cell_line)

        results = run_baselines(
            train,
            test,
            cell_line,
            cfg=baseline_cfg,
            gene_features=features,
            kinds=tuple(args.kinds),
            target_genes=target_genes,
            n_cells=args.n_cells,
            top_k=args.top_k,
            seed=args.seed,
        )
        print(f"\n--- {spec.name}, held out {cell_line} ---")
        print(format_scores(results))
        everything[f"{spec.name}:{cell_line}"] = results

    if args.out and everything:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(everything, indent=2, sort_keys=True))
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
