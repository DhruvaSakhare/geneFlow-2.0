#!/usr/bin/env python
"""Differential expression over the KOLF2.1J atlas, to produce our own DEG table.

The project's ``min_degs: 10`` filter currently has nothing behind it: the figure of 1,332
perturbations clearing ten DEGs comes from the paper, and no per-gene DEG table exists on
``/work3``. Inheriting a count from someone else's figure means the filter cannot be applied to
our own splits, and it means a disagreement between their pipeline and ours would never surface.
So this computes the table, caches it, and reports whether our count reproduces theirs.

**How it reads 189 GB.** ``X`` is ``csc``, 2,659,209 cells x 37,567 genes with 7.87e9 nonzeros, so
one gene is one contiguous slice of ``data``/``indices``. The pass is therefore gene by gene, and
nothing larger than one gene's nonzeros is ever resident. Per gene it accumulates, per
``(perturbation, batch)`` group, the count, sum and sum of squares of the library-size normalised
log1p value — with ``np.bincount``, not ``np.add.at``, which is two orders of magnitude slower at
this nonzero count. Zeros contribute nothing to the sums and are already counted in the group
sizes, which come from ``obs``.

**The test.** Each perturbation is compared against the non-targeting controls *of its own batch*,
which is the atlas's own batch handling. The per-batch control mean is subtracted from the
per-batch perturbation mean and the batches are pooled by cell count, so a perturbation spread
unevenly across batches is not credited with a batch effect. The statistic is Welch's t with the
control mean's own standard error folded in; p-values come from the normal approximation, which at
these group sizes is indistinguishable from the t distribution and avoids a per-gene
degrees-of-freedom table. Multiple testing is Benjamini-Hochberg **per perturbation**, since the
question asked of each one is "how many genes did this move".

Usage::

    python scripts/kolf_degs.py --out /work3/$USER/geneflow2/data/kolf_degs.parquet
    python scripts/kolf_degs.py --max-genes 500 --out /tmp/probe.parquet   # a quick probe first
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from geneflow.utils.logging import configure_logging, get_logger  # noqa: E402

logger = get_logger("kolf_degs")

ATLAS = "/work3/s225191/vcc/data/public/nourreddine_2024_kolf/KOLF_Pan_Genome_QC_Filtered.h5ad"
CONTROL = "NTC"


def _as_str(values: np.ndarray) -> np.ndarray:
    """Decode HDF5 byte strings to ``str``.

    h5py hands back ``bytes`` for a fixed-length string dataset, and ``str(b"NTC")`` is
    ``"b'NTC'"`` — which matches no control label and fails with a message that looks like the
    data is wrong rather than the reader.
    """
    return np.asarray(
        [v.decode() if isinstance(v, bytes | np.bytes_) else str(v) for v in values], dtype=object
    )


def _categorical(group: h5py.Group, key: str) -> np.ndarray:
    """Read an ``obs`` column, resolving AnnData's categorical encoding to strings."""
    node = group[key]
    if isinstance(node, h5py.Group):  # codes + categories
        categories = _as_str(node["categories"][:])
        codes = np.asarray(node["codes"][:])
        return np.where(codes >= 0, categories[np.maximum(codes, 0)], "").astype(object)
    values = node[:]
    categories_ref = node.attrs.get("categories")
    if categories_ref is not None:  # the old layout: codes here, categories elsewhere
        categories = _as_str(group.file[categories_ref][:])
        return categories[np.asarray(values)].astype(object)
    if values.dtype.kind in {"S", "O"}:
        return _as_str(values)
    return values


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", default=ATLAS, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="destination .parquet")
    parser.add_argument("--control-label", default=CONTROL)
    parser.add_argument("--pert-column", default="gene_target")
    parser.add_argument("--batch-column", default="batch")
    parser.add_argument("--total-counts-column", default="total_counts")
    parser.add_argument("--target-sum", type=float, default=1e4)
    parser.add_argument("--alpha", type=float, default=0.05, help="BH false discovery rate")
    parser.add_argument(
        "--min-effect",
        type=float,
        default=0.1,
        help="floor on |mean log1p shift| for the effect-filtered count, reported alongside",
    )
    parser.add_argument(
        "--max-genes",
        type=int,
        default=None,
        help="probe mode: process only the first N gene columns",
    )
    parser.add_argument(
        "--replicate-unit",
        choices=("grna", "channel", "cell"),
        default="grna",
        help=(
            "what counts as a replicate. 'cell' tests cells as if independent, which they are "
            "not — cells of one perturbation share a guide, a droplet channel and a batch — and "
            "a null check shows it calls a DEG on essentially every gene. 'grna' aggregates each "
            "guide to a pseudobulk and tests the guides of a target, which is the replication "
            "the experiment actually has. 'channel' is the same idea at droplet-channel level."
        ),
    )
    parser.add_argument("--min-replicates", type=int, default=2)
    parser.add_argument("--min-cells", type=int, default=20, help="skip thinner perturbations")
    parser.add_argument("--report-every", type=int, default=2000)
    parser.add_argument(
        "--save-matrices",
        type=Path,
        default=None,
        help=(
            "write the per-(perturbation, gene) t statistics and mean shifts here as .npz. "
            "Worth doing on any full pass: re-thresholding then costs seconds instead of another "
            "read of the 189 GB atlas."
        ),
    )
    parser.add_argument(
        "--null-perturbations",
        type=int,
        default=0,
        help=(
            "split the controls into this many fake perturbations of typical size and test them "
            "too. A per-cell test treats cells as independent replicates, which they are not, so "
            "this measures how many DEGs the test invents for a perturbation that did nothing."
        ),
    )
    return parser.parse_args(argv)


def _replicate_pass(
    *,
    handle: h5py.File,
    args: argparse.Namespace,
    perts: np.ndarray,
    pert_index: np.ndarray,
    batch_index: np.ndarray,
    replicate_label: np.ndarray,
    totals: np.ndarray,
    var_names: np.ndarray,
    control_row: int,
    n_batches: int,
    started: float,
) -> int:
    """Test replicate pseudobulks rather than cells.

    One replicate is one guide (or one droplet channel) within one batch. Each is reduced to a
    pseudobulk mean per gene, each is centred on the mean of the control replicates of its own
    batch, and a target's replicates are then tested against zero with a one-sample t. The
    degrees of freedom are the replicates a target actually has — typically two or three guides —
    which is the whole point: the cell-level test borrows power from cells that are not
    independent, and a null check shows it then calls a DEG on nearly every gene.
    """
    replicate_key = np.char.add(
        np.asarray(replicate_label, dtype=str), np.asarray(batch_index, dtype=str)
    )
    replicates, replicate_index = np.unique(replicate_key, return_inverse=True)
    n_reps = len(replicates)
    rep_size = np.bincount(replicate_index, minlength=n_reps).astype(np.float64)

    # Each replicate belongs to exactly one target and one batch, by construction.
    rep_target = np.zeros(n_reps, dtype=np.int64)
    rep_batch = np.zeros(n_reps, dtype=np.int64)
    rep_target[replicate_index] = pert_index
    rep_batch[replicate_index] = batch_index

    keep = rep_size >= args.min_cells
    n_perts = len(perts)
    reps_per_target = np.bincount(rep_target[keep], minlength=n_perts)
    is_control_rep = keep & (rep_target == control_row)
    logger.info(
        "%d replicates (%s x batch), %d above %d cells; median %d per target; %d control",
        n_reps,
        args.replicate_unit,
        int(keep.sum()),
        args.min_cells,
        int(np.median(reps_per_target[reps_per_target > 0])),
        int(is_control_rep.sum()),
    )

    x = handle["X"]
    indptr = np.asarray(x["indptr"][:], dtype=np.int64)
    n_genes = len(var_names) if args.max_genes is None else min(args.max_genes, len(var_names))
    scale = (args.target_sum / np.maximum(totals, 1.0)).astype(np.float64)

    t_stats = np.zeros((n_perts, n_genes), dtype=np.float32)
    effects = np.zeros((n_perts, n_genes), dtype=np.float16)
    control_by_batch = [np.flatnonzero(is_control_rep & (rep_batch == b)) for b in range(n_batches)]

    for gene in range(n_genes):
        start, stop = int(indptr[gene]), int(indptr[gene + 1])
        if stop > start:
            rows = np.asarray(x["indices"][start:stop], dtype=np.int64)
            values = np.log1p(np.asarray(x["data"][start:stop], dtype=np.float64) * scale[rows])
            sums = np.bincount(replicate_index[rows], weights=values, minlength=n_reps)
        else:
            sums = np.zeros(n_reps)
        rep_mean = sums / np.maximum(rep_size, 1.0)

        baseline = np.zeros(n_batches)
        for b, members in enumerate(control_by_batch):
            if len(members):
                baseline[b] = rep_mean[members].mean()
        centred = np.where(keep, rep_mean - baseline[rep_batch], 0.0)

        n_t = np.bincount(rep_target[keep], minlength=n_perts).astype(np.float64)
        total = np.bincount(rep_target[keep], weights=centred[keep], minlength=n_perts)
        square = np.bincount(rep_target[keep], weights=centred[keep] ** 2, minlength=n_perts)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_t = np.where(n_t > 0, total / np.maximum(n_t, 1.0), 0.0)
            var_t = np.where(
                n_t > 1,
                np.maximum(square / np.maximum(n_t, 1.0) - mean_t**2, 0.0)
                * n_t
                / np.maximum(n_t - 1.0, 1.0),
                0.0,
            )
            se = np.sqrt(var_t / np.maximum(n_t, 1.0))
            t_stats[:, gene] = np.where((n_t >= args.min_replicates) & (se > 0), mean_t / se, 0.0)
        effects[:, gene] = mean_t.astype(np.float16)

        if (gene + 1) % args.report_every == 0:
            elapsed = time.time() - started
            logger.info(
                "%d/%d genes in %.0fs (%.1f genes/s, eta %.0f min)",
                gene + 1,
                n_genes,
                elapsed,
                (gene + 1) / elapsed,
                (n_genes - gene - 1) / max((gene + 1) / elapsed, 1e-9) / 60,
            )

    return _report(
        args=args,
        perts=perts,
        genes=var_names[:n_genes],
        t_stats=t_stats,
        effects=effects,
        sizes=np.bincount(pert_index, minlength=n_perts),
        df=np.maximum(reps_per_target.astype(np.float64) - 1.0, 1.0),
        started=started,
        replicates=reps_per_target,
    )


def _report(
    *,
    args: argparse.Namespace,
    perts: np.ndarray,
    genes: np.ndarray,
    t_stats: np.ndarray,
    effects: np.ndarray,
    sizes: np.ndarray,
    df: np.ndarray,
    started: float,
    replicates: np.ndarray | None = None,
) -> int:
    """Benjamini-Hochberg per perturbation, then the table and the summary."""
    import pandas as pd
    from scipy import stats

    if args.save_matrices:
        args.save_matrices.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.save_matrices,
            perturbations=np.asarray(perts, dtype=object),
            genes=np.asarray(genes, dtype=object),
            t=t_stats,
            effect=effects,
            sizes=sizes,
            df=df,
        )
        logger.info("wrote %s", args.save_matrices)

    n_perts, n_tested = t_stats.shape
    thresholds = args.alpha * (np.arange(1, n_tested + 1) / n_tested)

    # One perturbation at a time: vectorising over all of them needs several
    # (n_perts x n_genes) float64 matrices resident at once, for no gain.
    n_degs = np.zeros(n_perts, dtype=np.int32)
    n_degs_with_effect = np.zeros(n_perts, dtype=np.int32)
    for row in range(n_perts):
        p_row = 2.0 * stats.t.sf(np.abs(t_stats[row].astype(np.float64)), df=df[row])
        order = np.argsort(p_row)
        passed = p_row[order] <= thresholds
        if not passed.any():
            continue
        cut = n_tested - int(np.argmax(passed[::-1]))
        hits = order[:cut]
        n_degs[row] = cut
        n_degs_with_effect[row] = int(
            (np.abs(effects[row, hits].astype(np.float32)) >= args.min_effect).sum()
        )

    frame = pd.DataFrame(
        {
            "target_gene": perts,
            "n_cells": sizes,
            "n_degs": n_degs,
            "n_degs_with_effect": n_degs_with_effect,
        }
    )
    if replicates is not None:
        frame["n_replicates"] = replicates
    frame = frame[frame["target_gene"] != args.control_label]
    frame = frame[frame["n_cells"] >= args.min_cells]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out, index=False)

    is_null = frame["target_gene"].astype(str).str.startswith("__null_")
    real = frame[~is_null]
    summary = {
        "replicate_unit": args.replicate_unit,
        "genes_tested": int(n_tested),
        "perturbations": int(len(real)),
        "median_degs": float(real["n_degs"].median()),
        "clearing_10_degs": int((real["n_degs"] >= 10).sum()),
        "clearing_10_degs_with_effect": int((real["n_degs_with_effect"] >= 10).sum()),
        "paper_reports": 1332,
    }
    if is_null.any():
        null = frame[is_null]
        summary["null"] = {
            "perturbations": int(len(null)),
            "median_degs": float(null["n_degs"].median()),
            "clearing_10_degs": int((null["n_degs"] >= 10).sum()),
        }
    print(json.dumps(summary, indent=2))
    logger.info("wrote %s in %.1f min", args.out, (time.time() - started) / 60)

    novel_path = args.out.parent / "gene_overlap.json"
    if novel_path.exists():
        novel = set(json.load(novel_path.open())["novel"])
        in_novel = real[real["target_gene"].isin(novel)]
        print(
            json.dumps(
                {
                    "novel_genes": int(len(in_novel)),
                    "novel_clearing_10_degs": int((in_novel["n_degs"] >= 10).sum()),
                    "novel_clearing_10_with_effect": int(
                        (in_novel["n_degs_with_effect"] >= 10).sum()
                    ),
                },
                indent=2,
            )
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging()
    started = time.time()

    with h5py.File(args.atlas, "r") as handle:
        obs = handle["obs"]
        perturbation = _categorical(obs, args.pert_column)
        batch = _categorical(obs, args.batch_column)
        totals = np.asarray(handle["obs"][args.total_counts_column][:], dtype=np.float64)
        var_names = _categorical(handle["var"], "_index")

        if args.null_perturbations:
            # Carve fake perturbations out of the control pool. They are removed from the
            # controls, not duplicated, or each would be tested against itself.
            control_cells = np.flatnonzero(perturbation == args.control_label)
            real_sizes = np.unique(
                perturbation[perturbation != args.control_label], return_counts=True
            )[1]
            typical = int(np.median(real_sizes))
            rng = np.random.default_rng(0)
            chosen = rng.permutation(control_cells)[: args.null_perturbations * typical]
            for k in range(args.null_perturbations):
                perturbation[chosen[k * typical : (k + 1) * typical]] = f"__null_{k:04d}"
            logger.info(
                "%d null perturbations of %d cells carved from %d controls",
                args.null_perturbations,
                typical,
                len(control_cells),
            )

        perts, pert_index = np.unique(perturbation, return_inverse=True)
        batches, batch_index = np.unique(batch, return_inverse=True)
        n_perts, n_batches = len(perts), len(batches)
        logger.info(
            "%d cells, %d genes, %d perturbation labels, %d batches",
            len(perturbation),
            len(var_names),
            n_perts,
            n_batches,
        )
        if args.control_label not in set(perts):
            raise SystemExit(
                f"control label {args.control_label!r} not in {args.pert_column}; saw e.g. "
                f"{list(perts[:5])}"
            )
        control_row = int(np.flatnonzero(perts == args.control_label)[0])

        if args.replicate_unit != "cell":
            unit = "gRNA" if args.replicate_unit == "grna" else "channel"
            replicate_label = _categorical(obs, unit)
            if args.null_perturbations:
                # A fake perturbation needs fake replicates too, or it has one replicate and no
                # variance. Its cells are split across as many pseudo-guides as a real target has.
                for k in range(args.null_perturbations):
                    mask = perturbation == f"__null_{k:04d}"
                    members = np.flatnonzero(mask)
                    for j, part in enumerate(np.array_split(members, 3)):
                        replicate_label[part] = f"__null_{k:04d}_{j}"
            return _replicate_pass(
                handle=handle,
                args=args,
                perts=perts,
                pert_index=pert_index,
                batch_index=batch_index,
                replicate_label=replicate_label,
                totals=totals,
                var_names=var_names,
                control_row=control_row,
                n_batches=n_batches,
                started=started,
            )

        # One key per (perturbation, batch); the scatter target for every gene.
        keys = (pert_index * n_batches + batch_index).astype(np.int64)
        n_keys = n_perts * n_batches
        group_sizes = np.bincount(keys, minlength=n_keys).reshape(n_perts, n_batches)
        scale = (args.target_sum / np.maximum(totals, 1.0)).astype(np.float64)

        x = handle["X"]
        indptr = np.asarray(x["indptr"][:], dtype=np.int64)
        n_genes = len(var_names) if args.max_genes is None else min(args.max_genes, len(var_names))

        # Held per gene and discarded; only the statistics below outlive the loop.
        t_stats = np.zeros((n_perts, n_genes), dtype=np.float32)
        effects = np.zeros((n_perts, n_genes), dtype=np.float16)

        control_n = group_sizes[control_row].astype(np.float64)
        pert_n = group_sizes.sum(axis=1).astype(np.float64)
        share = np.divide(
            group_sizes, np.maximum(pert_n, 1.0)[:, None], dtype=np.float64
        )  # n_pb / n_p

        for gene in range(n_genes):
            start, stop = int(indptr[gene]), int(indptr[gene + 1])
            if stop > start:
                rows = np.asarray(x["indices"][start:stop], dtype=np.int64)
                values = np.log1p(np.asarray(x["data"][start:stop], dtype=np.float64) * scale[rows])
                gene_keys = keys[rows]
                sums = np.bincount(gene_keys, weights=values, minlength=n_keys)
                squares = np.bincount(gene_keys, weights=values * values, minlength=n_keys)
            else:
                sums = np.zeros(n_keys)
                squares = np.zeros(n_keys)

            sums = sums.reshape(n_perts, n_batches)
            squares = squares.reshape(n_perts, n_batches)
            with np.errstate(invalid="ignore", divide="ignore"):
                means = np.where(group_sizes > 0, sums / np.maximum(group_sizes, 1), 0.0)
                variances = np.where(
                    group_sizes > 1,
                    np.maximum(squares / np.maximum(group_sizes, 1) - means**2, 0.0)
                    * group_sizes
                    / np.maximum(group_sizes - 1, 1),
                    0.0,
                )

            control_mean = means[control_row]
            control_var = variances[control_row]
            # Centre each batch on its own controls before pooling, which is the atlas's own
            # batch handling expressed at the level of means.
            centred = ((means - control_mean) * share).sum(axis=1)
            within = np.where(
                pert_n > n_batches,
                ((group_sizes - 1) * variances).sum(axis=1) / np.maximum(pert_n - n_batches, 1),
                0.0,
            )
            control_se = np.where(control_n > 0, control_var / np.maximum(control_n, 1), 0.0)
            control_term = (share**2 * control_se).sum(axis=1)
            se = np.sqrt(within / np.maximum(pert_n, 1) + control_term)
            with np.errstate(invalid="ignore", divide="ignore"):
                t_stats[:, gene] = np.where(se > 0, centred / se, 0.0)
            effects[:, gene] = centred.astype(np.float16)

            if (gene + 1) % args.report_every == 0:
                elapsed = time.time() - started
                logger.info(
                    "%d/%d genes in %.0fs (%.1f genes/s, eta %.0f min)",
                    gene + 1,
                    n_genes,
                    elapsed,
                    (gene + 1) / elapsed,
                    (n_genes - gene - 1) / max((gene + 1) / elapsed, 1e-9) / 60,
                )

    return _report(
        args=args,
        perts=perts,
        genes=var_names[:n_genes],
        t_stats=t_stats,
        effects=effects,
        sizes=group_sizes.sum(axis=1),
        df=np.maximum(pert_n - 1.0, 1.0),
        started=started,
    )


if __name__ == "__main__":
    raise SystemExit(main())
