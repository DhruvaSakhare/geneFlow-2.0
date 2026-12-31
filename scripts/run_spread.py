#!/usr/bin/env python
"""The spread metrics on a line read column-wise, with NO per-perturbation cell cap.

Why this is a separate entry point from ``run_calibration.py``. That script reads an h5ad a chunk
of CELLS at a time, which is the only sensible pattern on a row-sparse or dense file and the
pathological one on the KOLF2.1J atlas, which is stored ``csc_matrix``. Every cell cap in this
project comes from that access pattern, and the caps are what made KOLF2.1J look unmeasurable:
at the 50-cell cap a technical duplicate has 25 cells a half, and a covariance needs about ten
cells per gene, so five genes were scorable. The atlas itself has a median of 218 cells per
perturbation and 294 perturbations past 400, so the cells were always there.

:mod:`geneflow.data.cell_panel` reads the panel's COLUMNS instead and keeps whichever cells were
chosen before any expression was read, so the cap stops being a memory knob. This script points
that at one line and runs the same measurements ``run_calibration.py --distributional`` runs:

1. the dynamic range of each spread metric, technical duplicate against resampled control cells;
2. the arms' position between the best mean-shift prediction possible and real cells.

WHAT IT DELIBERATELY DOES NOT DO: fit the knowledge-layer arms. On a column-wise read the
training side is held as one mean per perturbation, and the arms' SPREAD scores are provably
identical to each other and to ``observed_mean`` whatever mean they predict — adding them would
widen the table by five identical columns. The arm row here is the mean baseline, which locates
the whole family; `tests/test_distributional_arms.py` is what says the rest of the family is on
the same spot. The mean-metric columns printed beside it therefore use a POOLED difference, and
say so, since per-(target, batch) sums over a panel this wide are a different job.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geneflow.data.cell_panel import read_cell_panel
from geneflow.data.gene_lists import read_gene_list
from geneflow.evaluation.calibration import aggregate, build_context, peak_memory_gb
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("run_spread")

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

MEAN_ORDER = ["wmse", "weighted_r2_deltactrl", "nir", "pearson_deltactrl", "mse_degs"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--panel", required=True, help="JSON gene list for the expression axis")
    parser.add_argument(
        "--cells-for",
        required=True,
        help="JSON gene list: the perturbations whose CELLS are kept. Everything else in the "
        "file contributes a streaming mean, so the training side uses every cell there is.",
    )
    parser.add_argument(
        "--held-out",
        default=None,
        help="JSON gene list naming the scored perturbations, a subset of --cells-for. Omitted, "
        "every perturbation with cells is scored and the training side is the streamed means.",
    )
    parser.add_argument("--target-key", default="gene_target")
    parser.add_argument("--batch-key", default="channel")
    parser.add_argument("--var-key", default="_index")
    parser.add_argument("--control-label", default="NTC")
    parser.add_argument("--total-counts-key", default="total_counts")
    parser.add_argument(
        "--max-cells-per-group",
        type=int,
        default=None,
        help="NO CAP by default, which is the point of this path. Pass one only to measure what "
        "a cap costs; the rows are then sampled at random, never taken in file order, since the "
        "atlas is ordered by channel and the first n cells of a perturbation are the channels it "
        "was sequenced in first.",
    )
    parser.add_argument("--max-control-cells", type=int, default=None, help="NO CAP by default")
    parser.add_argument("--min-cells", type=int, default=16)
    parser.add_argument("--covariance-genes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    return parser


def _table(rows: dict[str, dict[str, float]], metrics: list[str]) -> str:
    names = list(rows)
    width = max(len(m) for m in metrics) + 2
    out = [f"  {'metric':<{width}}" + "".join(f"{name:>22}" for name in names)]
    for metric in metrics:
        if not any(metric in rows[name] for name in names):
            continue
        line = f"  {metric:<{width}}"
        for name in names:
            value = rows[name].get(metric, float("nan"))
            line += f"{value:>22.4f}" if np.isfinite(value) else f"{'--':>22}"
        out.append(line)
    return "\n".join(out)


def main() -> int:
    args = build_parser().parse_args()
    configure_logging()

    panel = read_gene_list(args.panel)
    with_cells = read_gene_list(args.cells_for)
    held_out = set(read_gene_list(args.held_out)) if args.held_out else set(with_cells)
    missing = held_out - set(with_cells)
    if missing:
        raise SystemExit(
            f"{len(missing)} held-out genes have no cells kept ({sorted(missing)[:5]}); they must "
            "be a subset of --cells-for, or they cannot be scored as populations"
        )

    data = read_cell_panel(
        args.h5ad,
        panel,
        target_key=args.target_key,
        batch_key=args.batch_key,
        var_key=args.var_key,
        control_label=args.control_label,
        keep_cells_for=with_cells,
        total_counts_key=args.total_counts_key,
        max_cells_per_group=args.max_cells_per_group,
        max_control_cells=args.max_control_cells,
        seed=args.seed,
    )
    control = data.control_cells
    populations = {gene: data.population(gene) for gene in sorted(held_out)}
    depths = sorted(pop.shape[0] for pop in populations.values())
    logger.info(
        "%d scored populations, median %d cells (p10 %d, p90 %d), %d control cells, "
        "%d training means, peak %.1f GB",
        len(populations),
        int(np.median(depths)),
        int(np.percentile(depths, 10)),
        int(np.percentile(depths, 90)),
        control.shape[0],
        len(data.means),
        peak_memory_gb(),
    )
    channels = {gene: len(set(data.cell_batch[data.cell_target == gene])) for gene in populations}
    counts = sorted(channels.values())
    print(
        f"\nbatches ({args.batch_key}) per scored perturbation: median {int(np.median(counts))}, "
        f"min {min(counts)}, max {max(counts)}, "
        f"{sum(1 for c in counts if c < 2)} with fewer than two"
    )
    print(
        f"control cells span {len(set(data.cell_batch[data.cell_target == args.control_label]))} "
        f"of them"
    )

    # Training rows are the streamed means of every OTHER perturbation in the file, so this side
    # uses every cell the atlas has. Any perturbation whose cells were kept is excluded from it by
    # construction, including the ones with cells that are not scored.
    training = {gene: profile for gene, profile in data.means.items() if gene not in held_out}
    if not training:
        raise SystemExit("no training means; --cells-for may name every perturbation in the file")

    context = build_context(
        args.control_label,
        populations,
        training,
        control,
        list(data.genes),
        reference=list(populations.values()),
        seed=args.seed,
        min_cells=args.min_cells,
        keep_cells=True,
    )
    significant = [p.n_significant for p in context.perturbations.values()]
    print(
        f"\n================ {len(context.perturbations)} held out "
        f"({context.n_dropped} dropped), {context.n_train} training means, median "
        f"{int(np.median([p.n_cells for p in context.perturbations.values()]))} cells, median "
        f"{int(np.median(significant))} significant genes ================"
    )

    distributional = context.distributional_drf(top_n=args.covariance_genes)
    print(
        "\n  -- DYNAMIC RANGE FRACTION, DISTRIBUTIONAL "
        "(technical duplicate vs resampled control cells) --"
    )
    width = max(len(m) for m in distributional) + 2 if distributional else 2
    print(
        f"  {'metric':<{width}}{'DRF mean':>12}{'DRF median':>12}"
        f"{'positive':>14}{'negative':>14}{'perfect':>12}{'n':>7}"
    )
    for metric, row in distributional.items():
        print(
            f"  {metric:<{width}}{row['drf_mean']:>12.4f}{row['drf_median']:>12.4f}"
            f"{row['positive']:>14.4f}{row['negative']:>14.4f}"
            f"{row['perfect']:>12.4f}{int(row['n']):>7}"
        )
    if not distributional:
        print("  (no perturbation carried a usable distributional estimate)")

    controls = context.control_profiles()
    spread = context.score_arm_populations(
        {"mean_baseline": controls["mean_baseline"]}, top_n=args.covariance_genes
    )
    print(
        "\n  -- THE ARMS ON THE SPREAD METRICS (the mean expanded through a fixed control draw; "
        "every mean-shift arm lands on this row) --"
    )
    print(_table(spread, DISTRIBUTIONAL_ORDER))

    mean_table = {
        name: aggregate(context.score(controls[name]))
        for name in ("mean_baseline", "control_baseline", "interpolated_duplicate")
    }
    print(
        "\n  -- the mean metrics beside them, on a POOLED difference "
        "(see the module docstring) --"
    )
    print(_table(mean_table, MEAN_ORDER))

    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {
                    "n_held_out": len(context.perturbations),
                    "n_train": context.n_train,
                    "median_cells": float(np.median(depths)),
                    "n_control_cells": int(control.shape[0]),
                    "batches_per_perturbation_median": float(np.median(counts)),
                    "distributional_drf": distributional,
                    "spread_arms": spread,
                    "mean_metrics": mean_table,
                    "settings": vars(args),
                },
                indent=2,
            )
        )
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
