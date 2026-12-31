#!/usr/bin/env python
"""What do these metric values actually mean? Calibrate the scale from constant to oracle.

Every number reported so far sits on a scale nobody has calibrated. "Bilinear scores 0.614" is
uninterpretable without knowing what a perfect prediction scores, and what a prediction that is
wrong by a known amount scores. This builds both ends and some marked points in between.

Four kinds of arm, all through the SAME scorer, the same 236 held-out genes, the same cells:

* **oracle** -- predicts the measured held-out effect itself. Cheating by construction; never a
  model and never reported as one. It is the ceiling. If it does not land near the top of each
  metric's range, the metric is not measuring what we think it measures, and that finding outranks
  every ranking produced today.
* **oracle_noise_XX** -- the true effect plus Gaussian noise at XX% of that effect's own standard
  deviation. This is what makes the scale readable: it converts a score into "wrong by about this
  much". If an arm lands beside the 50% oracle, its error is roughly half the effect size.
* **split_half** -- the effect estimated from half of each perturbation's observed cells, scored
  against the other half. The honest ceiling for any model, because no prediction can beat the
  measurement's own reproducibility. With ~50 observed cells per perturbation this may sit well
  below the oracle, and if it does it bounds everything else.
* **mean_effect** -- the constant floor, for the other end of the scale.

The oracle reads the test effects, so it is deliberately confined to this script and takes them as
an explicit constructor argument. It is never registered in the baseline factory, so no fitted arm
can reach it by configuration.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from geneflow.baselines.mean_effect import MeanEffectBaseline
from geneflow.data.gene_lists import read_gene_list
from geneflow.data.loaders import load_populations
from geneflow.data.registry import specs_from_config
from geneflow.evaluation.report import score_context
from geneflow.models.predictor import resample
from geneflow.utils.logging import configure_logging, get_logger

# Importing a sibling script only works when the repository root is on sys.path, which is true when
# this is run from the root and false when a scheduler launches it any other way. Two cluster jobs
# died on "No module named 'scripts'" after loading their data, so the root is put on the path here
# rather than left to the launch command to remember.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logger = get_logger("oracle_scale")


def _predict_from_effects(
    effects: dict[str, np.ndarray],
    control: np.ndarray,
    n_cells: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Turn per-gene effect vectors into predicted cell populations.

    Deliberately the same construction every baseline uses -- resample control cells, add the
    effect -- so the only thing separating these arms from a real one is which effect vector goes
    in. A different sampling scheme here would make the oracle incomparable with the arms it is
    supposed to calibrate.
    """
    rng = np.random.default_rng(seed)
    return {
        gene: (resample(control, n_cells, rng) + effect).astype(np.float32)
        for gene, effect in effects.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--score-context", required=True)
    parser.add_argument("--target-genes", required=True)
    parser.add_argument("--noise-levels", nargs="+", type=float, default=[0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--max-cells-per-group", type=int, default=50)
    parser.add_argument("--n-cells", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    configure_logging()

    from geneflow.data.harmonise import GeneSpacePolicy, build_gene_space
    from geneflow.data.loaders import dataset_feature_axis
    from geneflow.data.multi import merge_populations
    from scripts.run_grid_multicontext import _split

    cfg = yaml.safe_load(Path(args.config).read_text())
    specs = [
        dataclasses.replace(
            spec,
            read=dataclasses.replace(spec.read, max_cells_per_group=args.max_cells_per_group),
        )
        for spec in specs_from_config(cfg)
    ]
    gene_space = list(
        build_gene_space(
            {spec.name: dataset_feature_axis(spec) for spec in specs},
            policy=GeneSpacePolicy.INTERSECTION,
        ).genes
    )
    data = merge_populations(load_populations(specs, gene_space=gene_space), specs)

    named = read_gene_list(args.target_genes)
    if named is None:
        raise SystemExit(f"{args.target_genes} holds no gene list")
    line = args.score_context
    train, test = _split(data, line, set(named))

    control = np.asarray(test.control[line], dtype=np.float32)
    keys = sorted((k for k in test.perturbed if k.cell_line == line), key=lambda k: k.target_gene)
    truth = {key.target_gene: np.asarray(test.mean_effect(key), np.float32) for key in keys}
    observed = {key.target_gene: np.asarray(test.perturbed[key], np.float32) for key in keys}
    print(f"\n{len(keys)} held-out perturbations in {line}, {control.shape[0]} control cells")

    arms: dict[str, dict[str, np.ndarray]] = {}

    # The ceiling. Scored against the same observed cells the real arms are scored against, so any
    # gap between this and 1.0 is the metric's own ceiling rather than a modelling shortfall.
    arms["oracle"] = _predict_from_effects(truth, control, args.n_cells, args.seed)

    rng = np.random.default_rng(args.seed + 1)
    for level in args.noise_levels:
        noisy = {}
        for gene, effect in truth.items():
            # Noise scaled to each effect's OWN spread, not a global one: a gene with a large
            # response and a gene with a small one must both be perturbed by the same relative
            # amount, or the level stops meaning one thing across the panel.
            scale = float(np.std(effect))
            noisy[gene] = (effect + rng.normal(0.0, level * scale, effect.shape)).astype(
                np.float32
            )
        arms[f"oracle_noise_{int(level * 100):03d}"] = _predict_from_effects(
            noisy, control, args.n_cells, args.seed
        )

    # Split half. The effect from one half of the cells, scored against the other half -- so this
    # arm is scored against DIFFERENT observed cells from every other arm, which is the point and
    # is also why it cannot simply be dropped into the same table without the caveat.
    half_rng = np.random.default_rng(args.seed + 2)
    split_effects: dict[str, np.ndarray] = {}
    split_observed: dict[str, np.ndarray] = {}
    control_mean = control.mean(axis=0)
    thin = 0
    for key in keys:
        cells = np.asarray(test.perturbed[key], np.float32)
        if cells.shape[0] < 4:  # two per half, or a "mean" is a single cell
            thin += 1
            continue
        order = half_rng.permutation(cells.shape[0])
        cut = cells.shape[0] // 2
        first, second = cells[order[:cut]], cells[order[cut:]]
        split_effects[key.target_gene] = (first.mean(axis=0) - control_mean).astype(np.float32)
        split_observed[key.target_gene] = second
    if thin:
        print(f"split_half skipped {thin} perturbation(s) with fewer than 4 observed cells")
    arms["split_half"] = _predict_from_effects(
        split_effects, control, args.n_cells, args.seed
    )

    floor = MeanEffectBaseline(per_line=True).fit(train)
    arms["mean_effect"] = _predict_from_effects(
        {key.target_gene: floor.effect_for(key) for key in keys},
        control,
        args.n_cells,
        args.seed,
    )

    results: dict[str, dict[str, float]] = {}
    for name, predicted in arms.items():
        against = split_observed if name == "split_half" else observed
        scores = score_context(
            predicted,
            against,
            control,
            feature_names=list(test.feature_names),
            top_k=args.top_k,
            seed=args.seed,
        )
        results[name] = {k: float(v) for k, v in scores.items()}
        interesting = {
            k: v for k, v in results[name].items() if k != "n_perturbations"
        }
        print(f"\n######## {name} ########")
        for metric, value in sorted(interesting.items()):
            print(f"  {metric:<28} {value:>9.4f}")
        if args.out:
            Path(args.out).write_text(json.dumps(results, indent=2))

    if args.out:
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
