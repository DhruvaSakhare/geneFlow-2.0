#!/usr/bin/env python
"""Genes that are OFF in a line's control cells yet reach a real level after some perturbation.

Dhruva's question: "can u see if some genes go from almost zero to high after perturbations".
It cannot be answered from the prebuilt effect files: those are restricted to a gene panel chosen
FROM CONTROL CELLS (kolf_expressed.json, detected in >=5% of control cells), so a gene that is off
in controls is excluded from them by construction. That is exactly the gene class asked about, so
the measurement has to go back to the full 37,567-gene axis.

Two stages, both cheap, because ``X`` is ``csc``: one gene is one contiguous slice.

  stage a -- read ``kolf_deg_stats.npz`` (full axis, batch-matched mean log1p shift per
             perturbation x gene, built 26 Dec) and take the genes whose LARGEST positive shift
             clears ``--min-effect``. A gene that is off in controls and high after a perturbation
             must have a large positive shift, so this cannot miss one; it only narrows the columns
             stage b has to read.
  stage b -- read those gene columns from the atlas and measure, per gene: the fraction of CONTROL
             cells with a nonzero count and the control mean, and per perturbation the perturbed
             mean, the number of perturbed cells carrying the gene at all, and the same mean in two
             random halves of that perturbation's cells.

Units everywhere are mean log1p(count * target_sum / cell total), target_sum 1e4, matching
``kolf_degs.py``. The control mean is kept per batch, so a perturbed mean can be set against the
control mean of the batches its cells actually sit in.

    python scripts/induced_genes.py --stage a --out data/induced_kolf_candidates.npz
    python scripts/induced_genes.py --stage b --candidates data/induced_kolf_candidates.npz \
        --out data/induced_kolf.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from geneflow.utils.logging import configure_logging, get_logger  # noqa: E402

logger = get_logger("induced_genes")

ATLAS = "/work3/s225191/vcc/data/public/nourreddine_2024_kolf/KOLF_Pan_Genome_QC_Filtered.h5ad"


def _as_str(values) -> np.ndarray:
    return np.asarray(
        [v.decode() if isinstance(v, bytes | np.bytes_) else str(v) for v in values], dtype=object
    )


def _categorical(group: h5py.Group, key: str) -> np.ndarray:
    node = group[key]
    if isinstance(node, h5py.Group):
        categories = _as_str(node["categories"][:])
        codes = np.asarray(node["codes"][:])
        return np.where(codes >= 0, categories[np.maximum(codes, 0)], "").astype(object)
    values = node[:]
    ref = node.attrs.get("categories")
    if ref is not None:
        return _as_str(group.file[ref][:])[np.asarray(values)].astype(object)
    if values.dtype.kind in {"S", "O"}:
        return _as_str(values)
    return values


def stage_a(args: argparse.Namespace) -> int:
    """Pick the gene columns worth reading, from the full-axis effect matrix."""
    z = np.load(args.deg_stats, allow_pickle=True)
    genes = _as_str(z["genes"])
    perts = _as_str(z["perturbations"])
    effect = z["effect"]
    logger.info("effect matrix %s over %d perturbations", effect.shape, len(perts))

    keep_rows = perts != args.control_label
    best = np.full(effect.shape[1], -np.inf, dtype=np.float32)
    best_row = np.zeros(effect.shape[1], dtype=np.int64)
    block = 512
    for start in range(0, effect.shape[0], block):
        rows = np.arange(start, min(start + block, effect.shape[0]))
        rows = rows[keep_rows[rows]]
        if rows.size == 0:
            continue
        chunk = effect[rows].astype(np.float32)
        local = chunk.argmax(axis=0)
        values = chunk[local, np.arange(chunk.shape[1])]
        better = values > best
        best = np.where(better, values, best)
        best_row = np.where(better, rows[local], best_row)

    order = np.argsort(-best)
    picked = order[best[order] >= args.min_effect][: args.max_genes]
    logger.info(
        "%d genes clear min-effect %.2f; keeping %d (largest shift %.2f, smallest kept %.2f)",
        int((best >= args.min_effect).sum()),
        args.min_effect,
        picked.size,
        float(best[picked[0]]) if picked.size else float("nan"),
        float(best[picked[-1]]) if picked.size else float("nan"),
    )
    np.savez(
        args.out,
        gene_index=picked.astype(np.int64),
        genes=np.asarray(genes[picked], dtype=object),
        best_effect=best[picked],
        best_perturbation=np.asarray(perts[best_row[picked]], dtype=object),
        all_best_effect=best,
        all_genes=np.asarray(genes, dtype=object),
    )
    logger.info("wrote %s", args.out)
    return 0


def stage_b(args: argparse.Namespace) -> int:
    """Measure control level and induced level for the picked gene columns."""
    started = time.time()
    cand = np.load(args.candidates, allow_pickle=True)
    gene_index = cand["gene_index"]

    with h5py.File(args.atlas, "r") as handle:
        obs = handle["obs"]
        targets = _categorical(obs, args.pert_column)
        batches = _categorical(obs, args.batch_column)
        totals = np.asarray(obs[args.total_counts_column][:], dtype=np.float64)
        # "_index", the same column kolf_degs.py used, so the gene positions in
        # kolf_deg_stats.npz are the positions read here. gene_ids holds Ensembl ids instead.
        var_names = _categorical(handle["var"], args.var_key)

        perts, pert_index = np.unique(targets, return_inverse=True)
        batch_names, batch_index = np.unique(batches, return_inverse=True)
        n_perts, n_batches = perts.size, batch_names.size
        control_row = int(np.flatnonzero(perts == args.control_label)[0])
        logger.info(
            "%d cells, %d perturbations, %d batches, control '%s' has %d cells",
            targets.size,
            n_perts,
            n_batches,
            args.control_label,
            int((pert_index == control_row).sum()),
        )

        keys = pert_index * n_batches + batch_index
        n_keys = n_perts * n_batches
        group_sizes = np.bincount(keys, minlength=n_keys).reshape(n_perts, n_batches)
        scale = (args.target_sum / np.maximum(totals, 1.0)).astype(np.float64)

        rng = np.random.default_rng(args.seed)
        half = rng.integers(0, 2, size=targets.size).astype(np.int8)
        half_sizes = np.stack(
            [
                np.bincount(keys[half == h], minlength=n_keys).reshape(n_perts, n_batches)
                for h in (0, 1)
            ]
        )

        n_cand = gene_index.size
        control_detect = np.zeros(n_cand, dtype=np.float64)
        control_mean = np.zeros((n_cand, n_batches), dtype=np.float64)
        pert_mean = np.zeros((n_cand, n_perts), dtype=np.float32)
        pert_support = np.zeros((n_cand, n_perts), dtype=np.int32)
        half_mean = np.zeros((2, n_cand, n_perts), dtype=np.float32)
        half_control = np.zeros((2, n_cand, n_batches), dtype=np.float64)

        x = handle["X"]
        indptr = np.asarray(x["indptr"][:], dtype=np.int64)
        control_cells = int(group_sizes[control_row].sum())

        for position, gene in enumerate(gene_index):
            start, stop = int(indptr[gene]), int(indptr[gene + 1])
            if stop <= start:
                continue
            rows = np.asarray(x["indices"][start:stop], dtype=np.int64)
            values = np.log1p(np.asarray(x["data"][start:stop], dtype=np.float64) * scale[rows])
            gene_keys = keys[rows]
            sums = np.bincount(gene_keys, weights=values, minlength=n_keys).reshape(
                n_perts, n_batches
            )
            support = np.bincount(gene_keys, minlength=n_keys).reshape(n_perts, n_batches)

            control_detect[position] = support[control_row].sum() / max(control_cells, 1)
            control_mean[position] = np.where(
                group_sizes[control_row] > 0,
                sums[control_row] / np.maximum(group_sizes[control_row], 1),
                0.0,
            )
            pert_mean[position] = (
                sums.sum(axis=1) / np.maximum(group_sizes.sum(axis=1), 1)
            ).astype(np.float32)
            pert_support[position] = support.sum(axis=1).astype(np.int32)

            gene_half = half[rows]
            for h in (0, 1):
                pick = gene_half == h
                hs = np.bincount(
                    gene_keys[pick], weights=values[pick], minlength=n_keys
                ).reshape(n_perts, n_batches)
                half_mean[h, position] = (
                    hs.sum(axis=1) / np.maximum(half_sizes[h].sum(axis=1), 1)
                ).astype(np.float32)
                half_control[h, position] = np.where(
                    half_sizes[h][control_row] > 0,
                    hs[control_row] / np.maximum(half_sizes[h][control_row], 1),
                    0.0,
                )

            if (position + 1) % args.report_every == 0:
                elapsed = time.time() - started
                logger.info(
                    "%d/%d genes in %.0fs (eta %.0f min)",
                    position + 1,
                    n_cand,
                    elapsed,
                    (n_cand - position - 1) / max((position + 1) / elapsed, 1e-9) / 60,
                )

    np.savez(
        args.out,
        genes=np.asarray(_as_str(cand["genes"]), dtype=object),
        gene_index=gene_index,
        best_effect=cand["best_effect"],
        perturbations=np.asarray(perts, dtype=object),
        batches=np.asarray(batch_names, dtype=object),
        control_row=control_row,
        control_detect=control_detect,
        control_mean=control_mean,
        pert_mean=pert_mean,
        pert_support=pert_support,
        pert_cells=group_sizes.sum(axis=1),
        pert_batch_share=(group_sizes / np.maximum(group_sizes.sum(axis=1, keepdims=True), 1)),
        half_mean=half_mean,
        half_control=half_control,
        half_cells=half_sizes.sum(axis=2),
        control_cells=control_cells,
        var_names_checked=np.asarray(var_names[gene_index], dtype=object),
    )
    logger.info("wrote %s in %.0fs", args.out, time.time() - started)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("a", "b"), required=True)
    parser.add_argument("--atlas", default=ATLAS)
    parser.add_argument("--deg-stats", default="/work3/s225191/geneflow2/data/kolf_deg_stats.npz")
    parser.add_argument("--candidates")
    parser.add_argument("--out", required=True)
    parser.add_argument("--control-label", default="NTC")
    parser.add_argument("--pert-column", default="gene_target")
    parser.add_argument("--batch-column", default="batch")
    parser.add_argument("--total-counts-column", default="total_counts")
    parser.add_argument("--var-key", default="_index")
    parser.add_argument("--target-sum", type=float, default=1e4)
    parser.add_argument(
        "--min-effect",
        type=float,
        default=0.3,
        help="stage a: smallest largest-positive mean log1p shift worth reading",
    )
    parser.add_argument("--max-genes", type=int, default=3000, help="stage a: cap on columns")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report-every", type=int, default=100)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv)
    if args.stage == "a":
        return stage_a(args)
    if not args.candidates:
        raise SystemExit("stage b needs --candidates")
    return stage_b(args)


if __name__ == "__main__":
    raise SystemExit(main())
