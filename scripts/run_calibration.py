#!/usr/bin/env python
"""Is our benchmark flat, or is the metric blind? Miller et al.'s calibration, on our lines.

Every conclusion in this project is blocked behind one question. Arm after arm ties the mean-effect
floor, and we cannot say whether that is because gene knowledge genuinely adds nothing at this
scale or because control-referenced delta Pearson — the metric all of it was measured on — cannot
tell an informed prediction from an uninformative one. Miller et al. (bioRxiv 2025.10.20.683304)
give a way to settle it that does not require believing either answer first: give the metric a
negative control that knows nothing and a positive control that knows a great deal, and measure
what fraction of the gap between them the metric realises.

This script runs that measurement per cell line and then re-scores every arm we have through the
metrics that survive it.

What it prints, per line:

1. **DRF per metric.** The calibration table. A metric near zero cannot support any claim on this
   line, in either direction.
2. **The controls' own scores**, so a DRF can be read against the numbers behind it.
3. **Every arm on every metric**, with the negative and positive controls in the same table.

Reading it. A line can fail in two different ways and they are told apart by looking across lines:
if WMSE and NIR have a healthy DRF on a line while delta Pearson does not, the metric was the
problem; if every metric has a near-zero DRF on that line, the line is underpowered and no metric
will rescue it. Our own depth ladder predicts the second for KOLF2.1J and the X-Atlas lines and
leaves H1 the only candidate for the first, so that is the prediction this run is testing.

Usage::

    python scripts/run_calibration.py configs/data/within_line.yaml \
        --lines vcc2025:H1 kolf21j:KOLF2.1J \
        --layers string=/work3/$USER/geneflow2/data/string64.npz \
        --out /work3/$USER/geneflow2/results/calibration.json
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
from pathlib import Path

import numpy as np
import yaml

from geneflow.data.gene_lists import read_gene_list
from geneflow.data.harmonise import GeneSpacePolicy, build_gene_space
from geneflow.data.loaders import dataset_feature_axis, load_populations
from geneflow.data.multi import merge_populations
from geneflow.data.registry import specs_from_config
from geneflow.evaluation.calibration import aggregate, build_context, peak_memory_gb
from geneflow.models.predictor import PopulationData
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("calibration_run")

#: The order metrics are printed in: the three the paper found consistently calibrated first, then
#: the two this project has been reporting, then the rest.
METRIC_ORDER = [
    "wmse",
    "weighted_r2_deltactrl",
    "nir",
    "pearson_deltactrl",
    "mse",
    "weighted_r2_deltapert",
    "pearson_deltapert",
    "r2_deltactrl",
    "mse_degs",
    "pearson_deltactrl_degs",
    "mae",
    "wmae",
    "r2_deltapert",
]

#: The spread metrics, delta forms first: those are the ones to report, since a prediction that
#: copies control cells has the controls' covariance exactly and the raw forms flatter it for the
#: same reason delta Pearson flattered a constant.
DISTRIBUTIONAL_ORDER = [
    "delta_cov_corr",
    "delta_cov_ccc",
    "delta_var_log_pearson",
    "bimodality_pearson",
    "bimodality_mae",
    "cov_eig_ratio",
    "cov_corr",
    "cov_ccc",
    "var_log_pearson",
    "var_log_ratio_abs",
    "n_genes_scored",
]


def load_layer(path: str) -> dict[str, np.ndarray]:
    """A knowledge layer's ``.npz`` as ``{gene: vector}``, reading each stored array once.

    Reading once is the whole point of this function existing rather than being three lines at the
    call site. An ``NpzFile`` is lazy: ``handle["emb"]`` decompresses the entire array and returns
    a fresh copy *every time it is indexed*. The natural-looking comprehension —
    ``{gene: handle["emb"][row] for row, gene in ...}`` — therefore decompresses an 18,500-row
    array once per gene. On a 4,000-row stand-in that is 2,800x slower than reading once, and on
    the real STRING file it is what made this measurement take minutes and climb past 90 GB with
    under 2 GB of data to hold.

    The same idiom is in ``run_within_line.py`` and ``scripts/layer_matrix.py``, which are being
    changed on other branches; they are paying the same cost and should call this once they land.
    """
    with np.load(path, allow_pickle=False) as handle:
        embeddings = handle["emb"]
        genes = handle["genes"]
        have = handle["have"]
    return {
        str(gene): embeddings[row]
        for row, (gene, ok) in enumerate(zip(genes, have, strict=True))
        if ok
    }


def _only(data: PopulationData, line: str, keys: list) -> PopulationData:
    """One line's populations over the given perturbations, and nothing else.

    Copied in spirit from ``run_within_line.py``: narrowing the control dict too is what stops a
    per-line baseline silently falling back to another line's cells.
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


def _arm_profiles(
    kind: str,
    train: PopulationData,
    test: PopulationData,
    line: str,
    genes: list[str],
    features: dict[str, np.ndarray] | None,
    seed: int,
) -> dict[str, np.ndarray] | None:
    """One arm's predicted expression profile per held-out gene, or None if it cannot be built.

    The arms predict a *population*; the calibrated metrics want one profile. Taking the mean is
    exact rather than lossy here, because every closed-form arm in this project builds its
    population as a resampled control plus one effect vector — the population's spread is the
    control's, which carries no information about the prediction.
    """
    from geneflow.baselines.factory import build_baseline
    from geneflow.evaluation.predictions import evaluate_predictor
    from geneflow.evaluation.report import _populations

    try:
        predictor = build_baseline(
            kind,
            {
                "bilinear": {"fallback": "bias"},
                "linear": {"fallback": "global"},
                "mean_effect": {"per_line": True},
            },
            seed=seed,
            gene_features=features,
        )
    except ValueError as error:
        logger.warning("skipping %s: %s", kind, error)
        return None

    predicted_set, _ = evaluate_predictor(
        predictor, train, test, line, target_genes=genes, n_cells=64
    )
    populations = _populations(predicted_set.target_genes, predicted_set.expression)
    return {
        gene: np.asarray(cells, dtype=np.float64).mean(axis=0)
        for gene, cells in populations.items()
        if gene in set(genes)
    }


def _format_table(rows: dict[str, dict[str, float]], metrics: list[str]) -> str:
    """Metrics down the side, arms across the top."""
    names = list(rows)
    if not names:
        return "  (nothing to show)"
    width = max(len(m) for m in metrics) + 2
    out = [f"  {'metric':<{width}}" + "".join(f"{name:>24}" for name in names)]
    for metric in metrics:
        if not any(metric in rows[name] for name in names):
            continue
        line = f"  {metric:<{width}}"
        for name in names:
            value = rows[name].get(metric, float("nan"))
            line += f"{value:>24.4f}" if np.isfinite(value) else f"{'--':>24}"
        out.append(line)
    return "\n".join(out)


def build_parser() -> argparse.ArgumentParser:
    """The CLI, separated from main so a test can check a flag without running anything."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--lines", nargs="+", required=True, help="context:line, one per fit")
    parser.add_argument("--layers", nargs="+", default=[], help="NAME=PATH")
    parser.add_argument("--kinds", nargs="+", default=["mean_effect", "linear", "bilinear"])
    parser.add_argument(
        "--held-out",
        default=None,
        help="a JSON gene list to hold out by name, instead of sampling --held-out-fraction of "
        "the line's perturbations. Everything else this run loads becomes training. Use it to "
        "ask one line's question of another line's cells; the answer only means something if "
        "both runs also share the cell cap and the gene axis.",
    )
    parser.add_argument("--held-out-fraction", type=float, default=0.2)
    parser.add_argument("--max-held-out", type=int, default=250)
    parser.add_argument(
        "--max-cells-per-group",
        type=int,
        default=200,
        help="cells read per perturbation. The technical duplicate halves whatever this gives, "
        "so a cap of 50 leaves 25 cells behind the positive control and the measurement is "
        "mostly noise. Raise it as far as the line and the memory allow.",
    )
    parser.add_argument(
        "--min-cells",
        type=int,
        default=12,
        help="perturbations with fewer cells are dropped, as in the paper's own preprocessing",
    )
    parser.add_argument("--gene-space", default=None, help="a JSON gene list for the axis")
    parser.add_argument(
        "--perturbations",
        default=None,
        help="a JSON list of target genes to load, instead of every perturbation in the line. "
        "KOLF2.1J has 11,688 perturbations and cannot be held at the cell counts this "
        "measurement needs, and it does not have to be: the technical duplicate is built per "
        "perturbation, so a defined subset answers the same question on fewer rows. Prefer a "
        "subset the project already uses — the 294 deep KOLF2.1J perturbations of the depth "
        "ladder — so the result sits beside an existing table rather than beside nothing.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=10000,
        help="rows the loader reads at a time. This, not the cell cap, is what sets the peak: a "
        "chunk is materialised at the file's FULL gene width before the panel is applied, so "
        "50,000 rows of an 18,080-gene file is 7 GB of transient before anything is kept. The "
        "first two H1 runs were killed at 32 and 64 GB with under 2 GB of data to hold.",
    )
    parser.add_argument(
        "--distributional",
        action="store_true",
        help="also measure the metrics computed on the SPREAD of each population (per-gene "
        "variance, gene-gene covariance, bimodality) and their dynamic range. Off by default "
        "because it keeps every held-out perturbation's CELLS in memory where the mean metrics "
        "need one vector each, and because it is only worth asking on a line deep enough to "
        "estimate a covariance: ten cells per gene, so 25 cells a half supports five genes.",
    )
    parser.add_argument(
        "--covariance-genes",
        type=int,
        default=None,
        help="how many genes the covariance and bimodality metrics are computed on. Left unset "
        "it follows the cell count at ten cells a gene, which is the right default and the wrong "
        "thing for a DEPTH LADDER: the H1 table's 200- and 800-cell columns were scored on 10 and "
        "40 genes, so the two differences are confounded and neither can be read alone. Fix it "
        "here to vary depth and gene count one at a time.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    configure_logging()

    # Naming the held-out perturbations rather than sampling them is what makes a gene-set control
    # possible: the same line, the same cells, the same training rows, and only the question
    # changed. The layer-matrix thread found that scoring KOLF2.1J on H1's own held-out genes moved
    # its linear arm from below its floor to above it, so part of "H1 is special" travels with the
    # genes. A dynamic range measured on one line's genes has to be checked the same way.
    named_held_out = set(read_gene_list(args.held_out)) if args.held_out else None

    # A job killed by the memory limit prints nothing about where it was. Setting
    # GENEFLOW_TRACE_STACKS=30 dumps this process's stack to stderr every thirty seconds, so a run
    # that dies silently still says which line it died on. Off unless asked for.
    if os.environ.get("GENEFLOW_TRACE_STACKS"):
        import faulthandler

        faulthandler.dump_traceback_later(
            float(os.environ["GENEFLOW_TRACE_STACKS"]), repeat=True, exit=False
        )

    specs = [
        dataclasses.replace(
            spec,
            read=dataclasses.replace(
                spec.read,
                max_cells_per_group=args.max_cells_per_group,
                chunk_size=args.chunk_size,
            ),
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
            raise SystemExit(f"none of {args.gene_space}'s genes are in the shared axis")
    logger.info("gene axis: %d genes", len(gene_space))

    target_genes = None
    if args.perturbations:
        # The project's gene lists are written at least three ways: a bare list, a dict under
        # "perturbations", and a dict under "genes" (which is what runs/<line>/panel.json and the
        # depth-ladder lists use). Reading them by hand here cost a run that died eight seconds in
        # with a KeyError. read_gene_list already knows every shape the project writes, so use it
        # rather than keeping a second, worse copy of that knowledge.
        target_genes = read_gene_list(args.perturbations)
        logger.info(
            "loading %d of the line's perturbations, from %s",
            len(target_genes),
            args.perturbations,
        )

    data = merge_populations(
        load_populations(specs, gene_space=gene_space, target_genes=target_genes), specs
    )
    held_bytes = sum(array.nbytes for array in data.perturbed.values()) + sum(
        array.nbytes for array in data.control.values()
    )
    logger.info(
        "loaded %d perturbed populations and %d controls, %.2f GB of matrices, peak %.1f GB",
        len(data.perturbed),
        len(data.control),
        held_bytes / (1024**3),
        peak_memory_gb(),
    )

    layers: dict[str, dict[str, np.ndarray]] = {}
    for item in args.layers:
        if "=" not in item:
            raise SystemExit(f"--layers takes NAME=PATH, got {item!r}")
        name, _, path = item.partition("=")
        layers[name] = load_layer(path)
    if not layers:
        layers = {"none": {}}

    results: dict[str, dict] = {}
    for line in args.lines:
        keys = sorted((k for k in data.perturbed if k.cell_line == line), key=lambda k: str(k))
        if len(keys) < 20:
            print(f"\n!!!! {line}: only {len(keys)} perturbations, skipping")
            continue

        if named_held_out is None:
            n_held = min(args.max_held_out, max(2, int(len(keys) * args.held_out_fraction)))
            picked = np.random.default_rng(args.seed).choice(len(keys), size=n_held, replace=False)
            held = {keys[i] for i in picked}
        else:
            held = {k for k in keys if k.target_gene in named_held_out}
            missing = named_held_out - {k.target_gene for k in held}
            print(
                f"\n{line}: holding out {len(held)} named perturbations"
                + (f", {len(missing)} of the list not perturbed here" if missing else "")
            )
            if len(held) < 2 or len(held) == len(keys):
                print(f"!!!! {line}: the named held-out set leaves no usable split, skipping")
                continue
        train = _only(data, line, [k for k in keys if k not in held])
        test = _only(data, line, sorted(held, key=str))

        # DOES BATCH-MATCHED DIFFERENCING ACTUALLY REACH THE EFFECTS? Not a rhetorical question.
        # On 27 Dec the loader logged "effects will be computed within batch" truthfully and the
        # labels were then dropped in three separate places downstream, so every number that night
        # was a pooled difference and nothing said so. The loader's log is a statement about the
        # file; this is a statement about the arrays the arms will actually fit, taken by asking
        # PopulationData the same question the arms ask it. A median of 0 here means the labels
        # were lost between the file and this line, whatever the loader said.
        contributing = [
            0 if (per_batch := train.effect_per_batch(key)) is None else len(per_batch)
            for key in list(train.perturbed)[:200]
        ]
        print(
            f"\n{line}: batches behind each training effect over "
            f"{len(contributing)} sampled perturbations - median "
            f"{int(np.median(contributing))}, min {min(contributing)}, max {max(contributing)}, "
            f"{sum(1 for c in contributing if c == 0)} with none"
        )
        if max(contributing) == 0:
            logger.warning(
                "%s: NO perturbation is differenced within batch; every effect below is a "
                "pooled difference. Check the config's obs_keys.batch and that nothing between "
                "the loader and here dropped the labels.",
                line,
            )

        # The vs-rest DEG reference is every perturbed cell in the line that this run holds, not
        # only the held-out ones. With a few dozen held-out perturbations as the only reference,
        # "differs from the other perturbations" would be a far weaker statement than intended.
        reference = [np.asarray(cells) for cells in train.perturbed.values()] + [
            np.asarray(cells) for cells in test.perturbed.values()
        ]
        context = build_context(
            line,
            {key.target_gene: np.asarray(cells) for key, cells in test.perturbed.items()},
            {
                key.target_gene: np.asarray(cells, dtype=np.float64).mean(axis=0)
                for key, cells in train.perturbed.items()
            },
            np.asarray(test.control[line]),
            list(test.feature_names),
            reference=reference,
            seed=args.seed,
            min_cells=args.min_cells,
            keep_cells=args.distributional,
        )
        del reference
        gc.collect()

        depths = [p.n_cells for p in context.perturbations.values()]
        significant = [p.n_significant for p in context.perturbations.values()]
        print(
            f"\n================ {line}: {context.n_train} training rows, "
            f"{len(context.perturbations)} held out ({context.n_dropped} dropped), "
            f"median {int(np.median(depths))} cells, "
            f"median {int(np.median(significant))} significant genes ================"
        )

        drf = context.drf()
        print("\n  -- DYNAMIC RANGE FRACTION (interpolated duplicate vs mean baseline) --")
        width = max(len(m) for m in METRIC_ORDER) + 2
        print(
            f"  {'metric':<{width}}{'DRF mean':>12}{'DRF median':>12}"
            f"{'positive':>14}{'negative':>14}  negative control"
        )
        for metric in METRIC_ORDER:
            if metric not in drf:
                continue
            row = drf[metric]
            print(
                f"  {metric:<{width}}{row['drf_mean']:>12.4f}{row['drf_median']:>12.4f}"
                f"{row['positive']:>14.4f}{row['negative']:>14.4f}  {row['negative_control']}"
            )

        distributional = {}
        if args.distributional:
            distributional = context.distributional_drf(top_n=args.covariance_genes)
            print(
                "\n  -- DYNAMIC RANGE FRACTION, DISTRIBUTIONAL "
                "(technical duplicate vs resampled control cells) --"
            )
            dwidth = max(len(m) for m in distributional) + 2 if distributional else 2
            print(
                f"  {'metric':<{dwidth}}{'DRF mean':>12}{'DRF median':>12}"
                f"{'positive':>14}{'negative':>14}{'perfect':>12}{'n':>7}"
            )
            for metric, row in distributional.items():
                print(
                    f"  {metric:<{dwidth}}{row['drf_mean']:>12.4f}{row['drf_median']:>12.4f}"
                    f"{row['positive']:>14.4f}{row['negative']:>14.4f}"
                    f"{row['perfect']:>12.4f}{int(row['n']):>7}"
                )
            if not distributional:
                print("  (no perturbation carried a usable distributional estimate)")

        controls = context.control_profiles()
        line_results: dict[str, dict] = {
            "n_train": context.n_train,
            "n_held_out": len(context.perturbations),
            "n_dropped": context.n_dropped,
            "median_cells": float(np.median(depths)),
            "median_significant_genes": float(np.median(significant)),
            "drf": drf,
            "distributional_drf": distributional,
            "layers": {},
        }

        for layer_name, features in layers.items():
            genes = context.genes
            covered = sum(1 for gene in genes if gene in features)
            print(f"\n  ---- {layer_name}: {covered} of {len(genes)} held-out genes covered ----")

            table: dict[str, dict[str, float]] = {}
            arm_profiles: dict[str, dict[str, np.ndarray]] = {}
            for control_name in (
                "mean_baseline",
                "control_baseline",
                "interpolated_duplicate",
            ):
                table[control_name] = aggregate(context.score(controls[control_name]))
            for kind in args.kinds:
                profiles = _arm_profiles(
                    kind,
                    train,
                    test,
                    line,
                    genes,
                    features if features else None,
                    args.seed,
                )
                if profiles is None:
                    continue
                missing = [gene for gene in genes if gene not in profiles]
                if missing:
                    logger.warning(
                        "%s/%s predicted %d of %d held-out genes; skipping",
                        layer_name,
                        kind,
                        len(genes) - len(missing),
                        len(genes),
                    )
                    continue
                table[kind] = aggregate(context.score(profiles))
                if args.distributional:
                    arm_profiles[kind] = profiles
                else:
                    del profiles
                gc.collect()

            print(_format_table(table, METRIC_ORDER))
            line_results["layers"][layer_name] = {
                "genes_covered": covered,
                "arms": table,
            }

            # The same arms on the SPREAD metrics. Each arm's mean is expanded back into the
            # population the arm actually emits — resampled control cells plus one effect vector
            # — with the control draw held fixed across arms, so the table isolates the predicted
            # mean's contribution to the spread. It has none: see
            # CalibratedContext.score_arm_populations. The two controls are printed with them, so
            # the family's position between "the best mean-shift arm possible" and "real cells"
            # is visible rather than asserted.
            if args.distributional and arm_profiles:
                spread = context.score_arm_populations(
                    arm_profiles, top_n=args.covariance_genes
                )
                print(
                    "\n  -- THE SAME ARMS ON THE SPREAD METRICS "
                    "(each mean expanded through a fixed control draw) --"
                )
                print(_format_table(spread, DISTRIBUTIONAL_ORDER))
                line_results["layers"][layer_name]["spread"] = spread
                arm_profiles.clear()
                gc.collect()
            if args.out:  # written per layer, so a later failure keeps the finished rows
                results[line] = line_results
                Path(args.out).write_text(json.dumps(results, indent=2))

        results[line] = line_results
        del context, train, test
        gc.collect()

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
