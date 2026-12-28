#!/usr/bin/env python
"""Read induced_genes.py stage b and answer: do genes go from off in controls to high?

A call is made per (gene, perturbation). A gene counts as OFF IN CONTROLS at a detection
threshold, and INDUCED when the perturbed mean clears a level threshold while the control mean of
the same batches does not reach half of it. Both halves of a random split of that perturbation's
cells must clear the level for the call to be called REPRODUCIBLE, and the call needs a minimum
number of perturbed cells actually carrying the gene before it is counted at all -- a gene at zero
in controls has a near-zero denominator, so a few counts in a thin population look enormous.

    python scripts/induced_report.py --effects data/induced_kolf.npz \
        --panel data/panels/kolf_expressed.json --out data/induced_kolf_report.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effects", required=True)
    parser.add_argument("--panel", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-support", type=int, default=10)
    parser.add_argument("--min-support-fraction", type=float, default=0.10)
    parser.add_argument("--min-pert-cells", type=int, default=20)
    args = parser.parse_args()

    z = np.load(args.effects, allow_pickle=True)
    genes = np.asarray([str(g) for g in z["genes"]])
    perts = np.asarray([str(p) for p in z["perturbations"]])
    control_row = int(z["control_row"])
    detect = z["control_detect"]                      # (gene,)
    control_mean = z["control_mean"]                  # (gene, batch)
    pert_mean = z["pert_mean"]                        # (gene, pert)
    support = z["pert_support"]                       # (gene, pert)
    pert_cells = z["pert_cells"]                      # (pert,)
    share = z["pert_batch_share"]                     # (pert, batch)
    half_mean = z["half_mean"]                        # (2, gene, pert)
    half_control = z["half_control"]                  # (2, gene, batch)

    panel = set(json.load(open(args.panel))["genes"])
    in_panel = np.asarray([g in panel for g in genes])

    # The control level to beat: each perturbation's own batches, weighted as its cells are spread.
    matched_control = control_mean @ share.T                       # (gene, pert)
    matched_half = np.stack([half_control[h] @ share.T for h in (0, 1)])

    usable = (pert_cells >= args.min_pert_cells) & (np.arange(perts.size) != control_row)
    support_ok = (support >= args.min_support) & (
        support >= args.min_support_fraction * np.maximum(pert_cells, 1)[None, :]
    )

    report: dict = {
        "line": "KOLF2.1J",
        "units": "mean log1p(count * 1e4 / cell total), batch-matched controls",
        "genes_read": int(genes.size),
        "genes_on_full_axis": 37567,
        "control_cells": int(z["control_cells"]),
        "perturbations_usable": int(usable.sum()),
        "panel_genes": len(panel),
        "candidates_in_panel": int(in_panel.sum()),
        "calibration": {
            "median_control_mean_of_panel_candidates": float(
                np.median((control_mean @ (share[usable].mean(axis=0)))[in_panel])
            ),
            "support_rule": f">= {args.min_support} cells and >= "
            f"{args.min_support_fraction:.0%} of the perturbation's cells",
        },
        "thresholds": {},
    }

    for detect_cut in (0.01, 0.05):
        off = detect < detect_cut
        for level in (0.5, 1.0, 1.5):
            induced = (
                (pert_mean >= level)
                & (matched_control < level / 2)
                & support_ok
                & usable[None, :]
                & off[:, None]
            )
            reproducible = induced & np.all(
                (half_mean >= level) & (matched_half < level / 2), axis=0
            )
            per_gene = induced.sum(axis=1)
            per_gene_rep = reproducible.sum(axis=1)
            hit = per_gene > 0
            hit_rep = per_gene_rep > 0
            # Same test with the support rule switched off, to size how many calls rest on a
            # handful of cells rather than on a real population shift.
            loose = (
                (pert_mean >= level)
                & (matched_control < level / 2)
                & usable[None, :]
                & off[:, None]
            )
            report["thresholds"][f"detect<{detect_cut:.0%}_level>={level}"] = {
                "genes_off_in_controls_read": int(off.sum()),
                "genes_induced": int(hit.sum()),
                "genes_induced_reproducible": int(hit_rep.sum()),
                "genes_induced_reproducible_outside_panel": int((hit_rep & ~in_panel).sum()),
                "genes_induced_reproducible_in_panel": int((hit_rep & in_panel).sum()),
                "calls_total": int(induced.sum()),
                "calls_reproducible": int(reproducible.sum()),
                "calls_without_support_rule": int(loose.sum()),
                "calls_dropped_by_support_rule": int(loose.sum() - induced.sum()),
                "perturbations_per_gene_reproducible": {
                    "median": float(np.median(per_gene_rep[hit_rep])) if hit_rep.any() else None,
                    "max": int(per_gene_rep.max()) if hit_rep.any() else 0,
                    "genes_with_one": int((per_gene_rep == 1).sum()),
                    "genes_with_2_to_9": int(((per_gene_rep >= 2) & (per_gene_rep <= 9)).sum()),
                    "genes_with_10_or_more": int((per_gene_rep >= 10).sum()),
                },
            }

    # Strongest examples, at the strictest definition that still has genes.
    off = detect < 0.01
    level = 1.0
    induced = (
        (pert_mean >= level)
        & (matched_control < level / 2)
        & support_ok
        & usable[None, :]
        & off[:, None]
    )
    reproducible = induced & np.all((half_mean >= level) & (matched_half < level / 2), axis=0)
    examples = []
    gene_rows = np.flatnonzero(reproducible.any(axis=1))
    strength = np.where(reproducible, pert_mean, -np.inf)
    for row in gene_rows[np.argsort(-strength[gene_rows].max(axis=1))][:40]:
        cols = np.flatnonzero(reproducible[row])
        cols = cols[np.argsort(-pert_mean[row, cols])]
        examples.append(
            {
                "gene": genes[row],
                "in_panel": bool(in_panel[row]),
                "control_detection": round(float(detect[row]), 5),
                "n_perturbations": int(cols.size),
                "top": [
                    {
                        "perturbation": perts[c],
                        "perturbed_mean": round(float(pert_mean[row, c]), 3),
                        "control_mean_matched": round(float(matched_control[row, c]), 4),
                        "half0": round(float(half_mean[0, row, c]), 3),
                        "half1": round(float(half_mean[1, row, c]), 3),
                        "cells": int(pert_cells[c]),
                        "cells_carrying_gene": int(support[row, c]),
                    }
                    for c in cols[:3]
                ],
            }
        )
    report["examples_detect_under_1pct_level_1.0"] = examples

    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "examples_detect_under_1pct_level_1.0"}, indent=2))
    print(json.dumps(examples[:12], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
