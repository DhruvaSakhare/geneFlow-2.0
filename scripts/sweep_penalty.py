#!/usr/bin/env python
"""Is the informed arm losing on information, or being shrunk toward the mean by its penalty?

The grid found that a constant mean-effect prediction matches every informed arm on every metric
computed from the per-perturbation mean. Before that is reported as "prior knowledge carries little
signal", one alternative has to be ruled out: both informed arms run at a FIXED penalty that nobody
tuned -- `alpha=1.0` for the linear arm, `ridge=1.0` for the bilinear one. A ridge shrinks a fit
toward its intercept, and this model's intercept is the mean effect. So a hard penalty would make
the informed arm *approach the floor by construction*, and "barely beats the mean" would be partly a
statement about the penalty rather than about the information.

This sweeps the penalty and reports two things the averaged table cannot show:

* whether any penalty lets a layer clear the floor, and by how much;
* on what fraction of held-out genes the informed arm beats the floor, and whether the gain is
  concentrated in a few genes or spread thin. An average that hides a subset where knowledge
  genuinely works is a different finding from a uniform nothing, and the two are indistinguishable
  in a mean.

    python scripts/sweep_penalty.py configs/data/two_stage.yaml --dataset kolf21j \
        --gene-features string64.npz --target-genes overlap.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from geneflow.baselines.factory import build_baseline
from geneflow.baselines.mean_effect import MeanEffectBaseline
from geneflow.data.gene_lists import read_gene_list
from geneflow.data.loaders import load_populations
from geneflow.data.registry import specs_from_config
from geneflow.evaluation.report import split_for_perturbations
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("sweep_penalty")


def _correlation(predicted: np.ndarray | None, observed: np.ndarray) -> float:
    """Pearson between two effect vectors, 0.0 where one is absent or does not vary."""
    if predicted is None:
        return 0.0
    if predicted.std() == 0 or observed.std() == 0:
        return 0.0
    return float(np.corrcoef(predicted, observed)[0, 1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--gene-features", required=True)
    parser.add_argument("--target-genes", required=True)
    parser.add_argument("--kind", default="bilinear", choices=["linear", "bilinear"])
    parser.add_argument("--hgnc", default=None)
    parser.add_argument("--max-cells-per-group", type=int, default=50)
    parser.add_argument(
        "--penalties",
        type=float,
        nargs="+",
        default=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
        help="the fixed default is 1.0, which sits in the middle of this range by coincidence",
    )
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
    import dataclasses

    specs = [
        dataclasses.replace(
            spec,
            read=dataclasses.replace(spec.read, max_cells_per_group=args.max_cells_per_group),
        )
        for spec in specs
    ]
    data = load_populations(specs)[args.dataset]

    with np.load(args.gene_features, allow_pickle=False) as handle:
        features = {
            str(gene): handle["emb"][row]
            for row, (gene, ok) in enumerate(zip(handle["genes"], handle["have"], strict=True))
            if ok
        }

    named = read_gene_list(args.target_genes)
    if named is None:
        raise SystemExit(f"{args.target_genes} holds no gene list")
    line = data.cell_lines[-1]
    observed_genes = {key.target_gene for key in data.perturbed if key.cell_line == line}
    test_genes = [gene for gene in named if gene in observed_genes]
    logger.info("%s: %d of %d named genes are perturbed here", line, len(test_genes), len(named))

    train, test = split_for_perturbations(data, line, test_genes)
    keys = sorted(test.perturbed, key=str)
    truth = {key: np.asarray(test.mean_effect(key), dtype=np.float64) for key in keys}

    def effect(model: object, key: object) -> np.ndarray | None:
        """One arm's predicted effect for one key, with each arm's own calling convention.

        The arms do not share a signature. MeanEffectBaseline.effect_for takes an ExperimentKey;
        the bilinear and linear arms take the target gene as a STRING and return None where the
        gene has no embedding, with the fallback applied in predict() rather than here. Passing a
        key to the latter returns None for every gene, which is what crashed the first run of this
        sweep -- and it crashed rather than silently scoring zero only because None has no .std.
        """
        try:
            value = model.effect_for(key)  # type: ignore[attr-defined]
        except (TypeError, AttributeError):
            value = None
        if value is None:
            gene = getattr(key, "target_gene", None)
            if gene is not None:
                value = model.effect_for(gene)  # type: ignore[attr-defined]
        if value is None:
            # No embedding: this is the fallback the grid applies, made explicit here.
            value = getattr(model, "_bias", None)
        return None if value is None else np.asarray(value, dtype=np.float64)

    floor = MeanEffectBaseline().fit(train)
    floor_scores = {key: _correlation(effect(floor, key), truth[key]) for key in keys}
    floor_mean = float(np.mean(list(floor_scores.values())))
    print(f"\nmean-effect floor: {floor_mean:.4f} mean per-gene correlation over {len(keys)} genes")

    option_key = "ridge" if args.kind == "bilinear" else "alpha"
    rows = []
    best = None
    for penalty in args.penalties:
        # build_baseline takes `cfg`, the whole baseline block, and reads each arm's own
        # sub-block from it -- not an `options` keyword, which it does not accept.
        model = build_baseline(
            args.kind,
            cfg={
                args.kind: {
                    option_key: penalty,
                    "fallback": "bias" if args.kind == "bilinear" else "global",
                }
            },
            gene_features=features,
            seed=0,
        ).fit(train)
        scores = {key: _correlation(effect(model, key), truth[key]) for key in keys}
        mean = float(np.mean(list(scores.values())))
        wins = sum(1 for key in keys if scores[key] > floor_scores[key])
        rows.append({"penalty": penalty, "mean": mean, "wins": wins})
        marker = " <- default" if penalty == 1.0 else ""
        print(
            f"  {option_key}={penalty:<8g} mean {mean:.4f}  "
            f"beats the floor on {wins}/{len(keys)} genes ({100 * wins / len(keys):.0f}%)"
            f"{marker}"
        )
        if best is None or mean > best["mean"]:
            best = {"penalty": penalty, "mean": mean, "scores": scores, "wins": wins}

    assert best is not None
    print(f"\nbest {option_key}: {best['penalty']:g}, mean {best['mean']:.4f} "
          f"against the floor's {floor_mean:.4f} (margin {best['mean'] - floor_mean:+.4f})")

    # Where the gain lives. A mean hides the difference between "knowledge helps a little
    # everywhere" and "knowledge helps a lot for a few genes and not at all for the rest", and
    # those are different findings about biology.
    gains = np.array([best["scores"][key] - floor_scores[key] for key in keys])
    order = np.argsort(gains)[::-1]
    total_gain = float(gains[gains > 0].sum())
    top_decile = max(1, len(keys) // 10)
    share = float(gains[order[:top_decile]].sum() / total_gain) if total_gain > 0 else float("nan")
    print(f"\nper-gene gain over the floor at the best {option_key}:")
    print(f"  median {float(np.median(gains)):+.4f}, mean {float(gains.mean()):+.4f}")
    print(f"  improves {int((gains > 0).sum())}/{len(keys)}, worsens {int((gains < 0).sum())}")
    print(f"  the top {top_decile} genes hold {100 * share:.0f}% of all the gain")
    print("  biggest gains: " + ", ".join(
        f"{str(keys[i]).split(':')[-1]} {gains[i]:+.3f}" for i in order[:5]
    ))
    print("  biggest losses: " + ", ".join(
        f"{str(keys[i]).split(':')[-1]} {gains[i]:+.3f}" for i in order[-5:]
    ))

    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {
                    "kind": args.kind,
                    "floor_mean": floor_mean,
                    "sweep": rows,
                    "best_penalty": best["penalty"],
                    "n_genes": len(keys),
                    "improves": int((gains > 0).sum()),
                    "top_decile_share_of_gain": share,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
