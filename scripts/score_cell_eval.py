#!/usr/bin/env python
"""Score every arm with cell-eval2's own vcc2026 profile, on our data and our splits.

cell-eval2 0.23.0 is the scorer of record. Our own metric implementations stay computed as a free
cross-check -- a disagreement between two independent implementations is worth knowing about -- but
they are development diagnostics and do not go in a reported table.

The ten vcc2026 metrics are all computed against the per-perturbation mean, so none of them needs a
decoder: the closed-form arms add a predicted shift to real control cells in gene space, which is
scorable as it stands. What they DO need is integer counts, because the profile pins
`input_type="counts"` and refuses fractional values. Rounding is the default here, chosen over
Poisson resampling because resampling adds noise to the population mean that the metrics are
computed from, which would be scoring our sampler rather than our model.

Coverage is printed for every row. A layer comparison read at each layer's own coverage reversed a
conclusion earlier today, so a score without its gene count is not reportable.

    python scripts/score_cell_eval.py configs/data/two_stage.yaml --dataset kolf21j \
        --kinds mean_effect linear bilinear --gene-features string64.npz --target-genes ov.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import yaml

from geneflow.baselines.factory import build_baseline
from geneflow.data.gene_lists import read_gene_list
from geneflow.data.loaders import load_populations
from geneflow.data.registry import specs_from_config
from geneflow.evaluation.cell_eval import VCC2026_METRICS, score_with_cell_eval
from geneflow.evaluation.report import split_for_perturbations
from geneflow.models.predictor import PredictionRequest
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("score_cell_eval")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--kinds", nargs="+", default=["mean_effect", "linear", "bilinear"])
    parser.add_argument("--gene-features", default=None)
    parser.add_argument("--target-genes", required=True)
    parser.add_argument("--max-cells-per-group", type=int, default=50)
    parser.add_argument("--n-cells", type=int, default=100)
    parser.add_argument("--counts-mode", default="round", choices=["round", "sample", "none"])
    parser.add_argument("--preset", default="vcc2026")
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
    specs = [
        dataclasses.replace(
            spec,
            read=dataclasses.replace(spec.read, max_cells_per_group=args.max_cells_per_group),
            # The profile pins counts, so the data must be read as counts. This is a change of
            # units rather than a flag, which is why scripts/check_counts_path.py has to pass
            # before any number from here is reported.
            # BOTH off. Turning off log1p alone leaves library-size scaling in place, which
            # divides by a per-cell total and makes integer counts fractional -- cell-eval2 then
            # refuses the real side of the comparison, not the prediction.
            normalisation=dataclasses.replace(
                spec.normalisation, log1p=False, target_sum=None
            ),
        )
        for spec in specs
    ]
    data = load_populations(specs)[args.dataset]

    features = None
    if args.gene_features:
        with np.load(args.gene_features, allow_pickle=False) as handle:
            features = {
                str(gene): handle["emb"][row]
                for row, (gene, ok) in enumerate(
                    zip(handle["genes"], handle["have"], strict=True)
                )
                if ok
            }

    named = read_gene_list(args.target_genes)
    if named is None:
        raise SystemExit(f"{args.target_genes} holds no gene list")
    line = data.cell_lines[-1]
    observed = {key.target_gene for key in data.perturbed if key.cell_line == line}
    test_genes = [gene for gene in named if gene in observed]

    # cell-eval2 resolves every perturbation label against var, so a target outside the panel
    # fails the whole run with a message about symbol mismatch.
    panel = set(data.feature_names)
    off_panel = [gene for gene in test_genes if gene not in panel]
    if off_panel:
        logger.warning(
            "%d of %d held-out genes are not in the %d-gene panel and are dropped: %s",
            len(off_panel),
            len(test_genes),
            len(panel),
            off_panel[:5],
        )
        test_genes = [gene for gene in test_genes if gene in panel]

    train, test = split_for_perturbations(data, line, test_genes)
    logger.info("%s: %d held-out genes, %d training", line, len(test_genes), len(train.perturbed))

    control = data.control[line]
    results: dict[str, dict[str, float]] = {}
    for kind in args.kinds:
        cfg = {kind: {"fallback": "bias" if kind == "bilinear" else "global"}}
        model = build_baseline(kind, cfg=cfg, gene_features=features, seed=0).fit(train)

        predicted_blocks, predicted_labels = [], []
        real_blocks, real_labels = [], []
        covered = 0
        clamped = 0
        total_values = 0
        for gene in sorted(test_genes):
            request = PredictionRequest(
                cell_line=line, target_gene=gene, control=control, n_cells=args.n_cells
            )
            try:
                block = model.predict(request)
            except KeyError:
                continue
            covered += 1
            # Clamp at zero before scoring. The arms add a predicted shift to real control counts,
            # and a shift more negative than a gene's control count produces a negative value,
            # which prepare_counts refuses outright. Clamping is not free -- it biases the
            # prediction upward exactly where the model predicts the strongest knockdown, which is
            # where it is most confident -- so the clamped fraction is reported alongside the
            # scores rather than applied silently.
            raw = np.asarray(block)
            clamped += int((raw < 0).sum())
            total_values += raw.size
            predicted_blocks.append(np.clip(raw, 0.0, None))
            predicted_labels += [gene] * len(block)

            truth = test.perturbed[next(k for k in test.perturbed if k.target_gene == gene)]
            real_blocks.append(np.asarray(truth))
            real_labels += [gene] * len(truth)

        # Controls go on both sides: every metric is measured against them.
        predicted_blocks.append(np.asarray(control))
        predicted_labels += [specs[0].control_label] * len(control)
        real_blocks.append(np.asarray(control))
        real_labels += [specs[0].control_label] * len(control)

        scores = score_with_cell_eval(
            np.vstack(predicted_blocks),
            predicted_labels,
            np.vstack(real_blocks),
            real_labels,
            list(data.feature_names),
            preset=args.preset,
            control=specs[0].control_label,
            counts_mode=args.counts_mode,
        )
        scores["genes_covered"] = float(covered)
        scores["pct_values_clamped"] = (
            100.0 * clamped / total_values if total_values else 0.0
        )
        results[kind] = scores
        logger.info("%s: scored %d of %d genes", kind, covered, len(test_genes))

    print(f"\n=== {args.preset} on {args.dataset}:{line}, counts_mode={args.counts_mode} ===")
    width = max(len(m) for m in VCC2026_METRICS) + 2
    header = "".join(f"{kind:>18}" for kind in args.kinds)
    print(f"{'metric':<{width}}{header}")
    for metric in (*VCC2026_METRICS, "genes_covered", "pct_values_clamped"):
        row = "".join(
            f"{results[kind].get(metric, float('nan')):>18.4f}" for kind in args.kinds
        )
        print(f"{metric:<{width}}{row}")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
