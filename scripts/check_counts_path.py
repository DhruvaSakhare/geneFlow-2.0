#!/usr/bin/env python
"""Do the counts path and the log1p path agree about how big each perturbation's effect is?

This is a guard, not a formatting check. cell-eval2's `vcc2026` profile pins `input_type="counts"`
while everything internal is log1p, so scoring through it is a change of units rather than a flag.
Two of this project's wrong numbers came from a units mismatch between a model and its scorer, and
both produced plausible-looking output -- a Wasserstein in the hundreds of thousands was the
obvious one, but a silently rescaled effect would not announce itself at all.

What can be compared across units is the *ordering*: which knockdowns move the cell most should not
depend on whether the axis is logarithmic or linear. Magnitudes legitimately differ by orders of
magnitude between the two, so comparing them directly would only measure the transform. A high rank
correlation means the counts path is measuring the same biology; a low one means it is measuring
something else and no number from it belongs in a table.

A perfect correlation is not expected and would be mildly suspicious. log1p compresses large counts
far more than small ones, so a gene whose effect is concentrated in a few highly expressed genes
ranks differently from one whose effect is spread across many lowly expressed ones. The threshold is
set accordingly.

Not to be confused with `geneflow.data.multi.check_units`, which checks that several datasets
*declare* the same units before they are merged. This checks something declarations cannot: that one
dataset, read two ways, describes the same biology.

    python scripts/check_counts_path.py configs/data/two_stage.yaml --dataset kolf21j
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
from pathlib import Path

import numpy as np
import yaml

from geneflow.data.loaders import load_populations
from geneflow.data.registry import specs_from_config
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("check_counts_path")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--max-cells-per-group", type=int, default=50)
    parser.add_argument(
        "--limit",
        type=int,
        default=200,
        help="perturbations to compare; the check is about agreement, not coverage",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.8,
        help=(
            "rank correlation below which the counts path is treated as measuring something other "
            "than the log1p path, and no cell-eval2 number may be reported"
        ),
    )
    args = parser.parse_args()
    configure_logging()

    specs = [
        spec
        for spec in specs_from_config(yaml.safe_load(Path(args.config).read_text()))
        if spec.name == args.dataset
    ]
    if not specs:
        raise SystemExit(f"{args.config} declares no dataset named {args.dataset!r}")

    sizes: dict[str, dict[str, float]] = {}
    for normalisation, log1p in (("log1p", True), ("none", False)):
        # The only difference between the two reads is the log1p flag. The target sum, the batch
        # handling and the cell cap are held identical, because the question is what the transform
        # does and nothing else.
        # The cell cap lives on ReadSpec, not in load_populations' kwargs: passing it as a keyword
        # reaches load_population, which does not accept it. Set on the spec, which is where every
        # other caller sets it.
        variants = [
            dataclasses.replace(
                spec,
                normalisation=dataclasses.replace(spec.normalisation, log1p=log1p),
                read=dataclasses.replace(
                    spec.read, max_cells_per_group=args.max_cells_per_group
                ),
            )
            for spec in specs
        ]
        data = load_populations(variants)[args.dataset]
        keys = sorted(data.experiment_keys(), key=str)[: args.limit]
        per_key: dict[str, float] = {}
        for key in keys:
            try:
                effect = data.mean_effect(key)
            except Exception as exc:  # a key with no control in its batch, say
                logger.debug("skipped %s: %s", key, exc)
                continue
            per_key[str(key)] = float(np.abs(effect).mean())
        sizes[normalisation] = per_key
        del data
        gc.collect()
        if per_key:
            values = list(per_key.values())
            logger.info(
                "%-6s %d perturbations, mean |effect| median %.4f, max %.4f",
                normalisation,
                len(per_key),
                float(np.median(values)),
                max(values),
            )

    shared = sorted(set(sizes["log1p"]) & set(sizes["none"]))
    if len(shared) < 20:
        raise SystemExit(
            f"only {len(shared)} perturbations are present in both paths, too few to conclude "
            "anything; raise --limit or check that both normalisations load the same split"
        )

    from scipy.stats import spearmanr

    log_values = [sizes["log1p"][key] for key in shared]
    raw_values = [sizes["none"][key] for key in shared]
    rho = float(spearmanr(log_values, raw_values).statistic)

    # Reported for scale, not compared: the ratio between the two medians is the transform, and
    # seeing it makes the magnitude difference concrete rather than alarming.
    ratio = float(np.median(raw_values) / np.median(log_values))
    print(f"\n{len(shared)} perturbations in both paths")
    print(f"median raw / median log1p effect size: {ratio:.1f}x")
    print(f"Spearman between the two paths' effect sizes: {rho:.4f}")

    if rho >= args.threshold:
        print(
            f"AGREE (>= {args.threshold}): the counts path orders perturbations the same way, so "
            "it is measuring the same biology on a different axis."
        )
        return 0
    print(
        f"DISAGREE (< {args.threshold}): the two paths do not even agree on which perturbations "
        "move the cell most. The counts path is wrong rather than interestingly different, and no "
        "cell-eval2 number computed through it should be reported."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
