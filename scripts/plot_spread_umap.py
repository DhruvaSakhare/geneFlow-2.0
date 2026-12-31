#!/usr/bin/env python
"""UMAPs of control cells, the real perturbed cells, and what a mean-shift arm predicts.

This is the picture behind the spread result. Every closed-form arm here predicts a perturbation
by resampling control cells and adding one effect vector, so its population is the control cloud
RIGIDLY TRANSLATED. The metrics say that cannot reproduce the real population's covariance or
bimodality; this draws the same thing, which is worth having because a reader who distrusts a DRF
can still see a translated blob beside a differently-shaped one.

Three panels per perturbation: real controls, the real perturbed cells, and the prediction built
with the arm given the TRUE mean — ``observed_mean``, the strongest mean-shift arm that can exist.
Giving it the answer is the point: whatever is still wrong in the third panel is wrong because the
prediction is a translation, not because its mean was off.

THE EMBEDDING IS FITTED ON ALL THREE POPULATIONS TOGETHER, not on the controls and then applied.
A UMAP fitted on controls alone chooses its neighbourhood structure from one cloud and then places
the others by extrapolation, which makes any difference between them partly an artefact of what
the fit never saw. Fitting on the union costs nothing and means the three panels share one
coordinate system honestly. UMAP preserves neighbourhoods, not distances, so the panels are read
for SHAPE and for whether a cloud splits, never for how far apart two blobs sit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from geneflow.data.cell_panel import read_cell_panel
from geneflow.data.gene_lists import read_gene_list
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("spread_umap")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--panel", required=True)
    parser.add_argument("--genes", required=True, help="JSON gene list: the perturbations to draw")
    parser.add_argument("--out", required=True, help="output PNG")
    parser.add_argument("--target-key", default="gene_target")
    parser.add_argument("--batch-key", default="channel")
    parser.add_argument("--var-key", default="_index")
    parser.add_argument("--control-label", default="NTC")
    parser.add_argument(
        "--control-cells",
        type=int,
        default=4000,
        help="controls to embed. Capped here and only here, because a UMAP over 146,747 cells is "
        "minutes of compute for a picture that is already saturated at a few thousand points; "
        "the measurement itself uses every control cell.",
    )
    parser.add_argument("--neighbours", type=int, default=30)
    parser.add_argument("--min-dist", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    configure_logging()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import umap

    genes = read_gene_list(args.genes)
    data = read_cell_panel(
        args.h5ad,
        read_gene_list(args.panel),
        target_key=args.target_key,
        batch_key=args.batch_key,
        var_key=args.var_key,
        control_label=args.control_label,
        keep_cells_for=genes,
        mean_targets=[],
        max_control_cells=args.control_cells,
        seed=args.seed,
    )
    control = np.asarray(data.control_cells, dtype=np.float64)
    control_mean = control.mean(axis=0)
    rng = np.random.default_rng(args.seed)

    present = [gene for gene in genes if data.population(gene).shape[0] >= 20]
    if not present:
        raise SystemExit("no requested perturbation has twenty cells in this file")

    figure, axes = plt.subplots(
        len(present), 3, figsize=(12, 3.6 * len(present)), squeeze=False
    )
    for row, gene in enumerate(present):
        observed = np.asarray(data.population(gene), dtype=np.float64)
        shift = observed.mean(axis=0) - control_mean
        picked = rng.integers(0, control.shape[0], size=observed.shape[0])
        predicted = control[picked] + shift

        stacked = np.vstack([control, observed, predicted])
        embedding = umap.UMAP(
            n_neighbors=args.neighbours,
            min_dist=args.min_dist,
            random_state=args.seed,
        ).fit_transform(stacked)
        parts = np.split(
            embedding, [control.shape[0], control.shape[0] + observed.shape[0]]
        )
        titles = (
            f"{args.control_label} controls, {control.shape[0]} cells",
            f"{gene}, {observed.shape[0]} real cells",
            f"{gene}, predicted by shifting controls to the true mean",
        )
        for column, (points, title, colour) in enumerate(
            zip(parts, titles, ("#8a8a8a", "#1f6fb4", "#c2521c"), strict=True)
        ):
            axis = axes[row][column]
            axis.scatter(points[:, 0], points[:, 1], s=2, alpha=0.35, c=colour, linewidths=0)
            axis.set_title(title, fontsize=9)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_xlim(embedding[:, 0].min() - 1, embedding[:, 0].max() + 1)
            axis.set_ylim(embedding[:, 1].min() - 1, embedding[:, 1].max() + 1)

    figure.suptitle(
        "One embedding per row, fitted on all three populations together. UMAP preserves "
        "neighbourhoods, not distances:\nread the SHAPE of each cloud and whether it splits, not "
        "how far apart two of them sit.",
        fontsize=9,
    )
    figure.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=150)
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
