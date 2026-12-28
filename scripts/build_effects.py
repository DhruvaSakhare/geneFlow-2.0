#!/usr/bin/env python
"""Per-perturbation effects from EVERY cell, by streaming the matrix instead of holding it.

Dhruva asked for as many cells as possible, and the oracle calibration showed why: split-half
reproducibility is 0.377 against a constant's 0.618, so the held-out target is noisier than the
thing it is meant to distinguish between. At about 50 cells per perturbation the benchmark cannot
resolve what the models are being asked to predict.

Raising the loader's cap does not work. Memory there scales with cells times the FULL var width,
because the panel is applied after reading -- 1.5 million KOLF2.1J cells at 37,567 genes is 225 GiB,
which is exactly where three jobs died at a 224 GiB limit. Raising the cap raises the wrong number.

The observation that makes the real fix cheap is that the closed-form arms never need the cells.
They need one mean effect vector per perturbation. A mean accumulates in a streaming pass, so the
memory can scale with *perturbations* rather than with cells:

* The matrix is **CSC** -- one contiguous slice per gene -- so a 4,000-gene panel reads 4,000 column
  slices and never touches the other 33,567. That is the whole reason this is affordable.
* ``obs`` carries ``total_counts``, so library-size normalisation needs no full rows either.
* ``log1p`` is applied per value before summing, not after. It is not linear, so accumulating raw
  counts and transforming the total would compute a different quantity -- and one that would look
  plausible. Zeros are left out of the sum entirely, which is exact, since ``log1p(0) == 0``.

Effects are differenced within batch, matching the rest of the pipeline: per-batch perturbed mean
minus that batch's control mean, averaged over the batches that carry both.

    python scripts/build_effects.py atlas.h5ad --panel panel_4000.json --out effects.npz \
        --target-col gene_target --batch-col channel --control-label non-targeting
"""

from __future__ import annotations

import argparse

import h5py
import numpy as np

from geneflow.data.gene_lists import read_gene_list
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("build_effects")


def _categorical(group: h5py.Group, name: str) -> np.ndarray:
    """One obs column as strings, whether it is stored categorically or as a plain array."""
    node = group[name]
    if isinstance(node, h5py.Group) and "categories" in node:
        categories = np.asarray(
            [c.decode() if isinstance(c, bytes) else str(c) for c in node["categories"][:]]
        )
        return categories[np.asarray(node["codes"][:])]
    values = np.asarray(node[:])
    if values.dtype.kind in "SO":
        return np.asarray([v.decode() if isinstance(v, bytes) else str(v) for v in values])
    return values.astype(str)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5ad")
    parser.add_argument("--panel", required=True, help="JSON list of gene symbols to keep")
    parser.add_argument("--out", required=True)
    parser.add_argument("--target-col", default="gene_target")
    parser.add_argument("--batch-col", default=None, help="omit for a pooled difference")
    parser.add_argument("--control-label", default="non-targeting")
    parser.add_argument(
        "--total-counts-col",
        default="total_counts",
        help="obs column holding each cell's library size. Where the file has none, the totals are "
        "summed from the matrix itself, which needs every gene and not just the panel.",
    )
    parser.add_argument(
        "--var-key",
        default="_index",
        help="the var column holding gene symbols. KOLF2.1J uses _index; the X-Atlas files use "
        "symbol, and reading the wrong one silently matches no panel gene.",
    )
    parser.add_argument(
        "--row-block",
        type=int,
        default=20000,
        help="cells per read for a dense matrix. Dense files have no per-gene slice, so they are "
        "read in row blocks at full width and narrowed to the panel in memory.",
    )
    parser.add_argument("--target-sum", type=float, default=1e4)
    parser.add_argument("--min-cells", type=int, default=2)
    parser.add_argument(
        "--max-control-cells",
        type=int,
        default=0,
        help="subsample the controls to this many cells in total, as the cell-based loader does. "
        "The point is not thrift: a noisy control mean is subtracted from EVERY perturbation, so "
        "it injects one shared component into every effect -- and a constant predicts a shared "
        "component perfectly. This flag exists to measure how much of the floor that is.",
    )
    parser.add_argument(
        "--halves",
        action="store_true",
        help="also write two effects per perturbation from disjoint halves of its cells, each "
        "differenced against its own half of the controls. Their agreement is the ceiling: how "
        "well the measurement predicts ITSELF at this cell count, which is the number that says "
        "whether the benchmark can resolve anything at all.",
    )
    args = parser.parse_args()
    configure_logging()

    panel = [str(g) for g in read_gene_list(args.panel) or []]
    if not panel:
        raise SystemExit(f"{args.panel} holds no gene list")

    with h5py.File(args.h5ad, "r") as handle:
        var = _categorical(handle["var"], args.var_key)
        obs = handle["obs"]
        targets = _categorical(obs, args.target_col)
        batches = (
            _categorical(obs, args.batch_col)
            if args.batch_col
            else np.zeros(len(targets), dtype="<U1")
        )
        if args.total_counts_col in obs:
            totals = np.asarray(obs[args.total_counts_col][:], dtype=np.float64)
            if totals.ndim != 1 or totals.shape[0] != targets.shape[0]:
                raise SystemExit(
                    f"{args.total_counts_col} has shape {totals.shape} for "
                    f"{targets.shape[0]} cells"
                )
        else:
            totals = None  # summed from the matrix below, which needs the whole width
            logger.info(
                "no %s column; library sizes will be summed from the matrix",
                args.total_counts_col,
            )

        position = {gene: i for i, gene in enumerate(var)}
        columns = [(gene, position[gene]) for gene in panel if gene in position]
        if not columns:
            raise SystemExit("none of the panel's genes are in this file's var")
        logger.info("panel: %d of %d genes present in var", len(columns), len(panel))

        # One group per (target, batch). Only occupied pairs get an id, so the arrays scale with
        # what the data actually contains rather than with the product of the two axes.
        # Factorise each axis and combine the codes numerically. Joining the two strings with a
        # separator does not work: numpy's fixed-width strings treat a trailing NUL as padding and
        # strip it, so "AAA\x00ch0" comes back as "AAAch0" and the pair can no longer be taken
        # apart -- and any printable separator can appear inside a real gene or batch name.
        target_names, target_codes = np.unique(targets, return_inverse=True)
        batch_names, batch_codes = np.unique(batches, return_inverse=True)
        combined = target_codes.astype(np.int64) * len(batch_names) + batch_codes
        present, group_of = np.unique(combined, return_inverse=True)
        n_groups = len(present)
        group_target = target_names[present // len(batch_names)]
        group_batch = batch_names[present % len(batch_names)]
        counts = np.bincount(group_of, minlength=n_groups).astype(np.float64)
        # Halves are assigned per cell WITHIN its group, so each half of a perturbation is
        # differenced against the matching half of that batch's controls and the two are fully
        # independent. Alternating by position within the group keeps the halves equal in size
        # even for a group of three cells, where a coin flip often would not.
        if args.halves:
            order = np.argsort(group_of, kind="stable")
            half = np.empty(len(group_of), dtype=np.int64)
            half[order] = np.arange(len(order)) % 2
            fine_of = group_of * 2 + half
            n_fine = n_groups * 2
            fine_counts = np.bincount(fine_of, minlength=n_fine).astype(np.float64)
        else:
            fine_of = group_of
            n_fine = n_groups
            fine_counts = counts
        logger.info(
            "%d cells, %d distinct (target, batch) groups, %d targets, %d batches",
            len(targets),
            n_groups,
            len(np.unique(targets)),
            len(np.unique(batches)),
        )

        if args.max_control_cells:
            # Drop control cells from the accounting entirely, so the kept ones are all that any
            # effect is differenced against -- the same deficit the cell-based pipeline has.
            control_rows = np.flatnonzero(targets == args.control_label)
            if len(control_rows) > args.max_control_cells:
                dropped = np.random.default_rng(0).permutation(control_rows)[
                    args.max_control_cells :
                ]
                keep_mask = np.ones(len(targets), dtype=bool)
                keep_mask[dropped] = False
                logger.info(
                    "controls subsampled from %d to %d cells",
                    len(control_rows),
                    args.max_control_cells,
                )
            else:
                keep_mask = np.ones(len(targets), dtype=bool)
        else:
            keep_mask = None

        if keep_mask is not None:
            # Zero scale contributes nothing to a sum and the counts are recomputed below, so the
            # dropped cells leave no trace rather than being averaged in with weight zero.
            fine_of = np.where(keep_mask, fine_of, n_fine)
            fine_of_padded = True
            n_fine = n_fine + 1
            fine_counts = np.bincount(fine_of, minlength=n_fine).astype(np.float64)[:-1]
            counts = np.bincount(
                np.where(keep_mask, group_of, n_groups), minlength=n_groups + 1
            ).astype(np.float64)[:-1]
        else:
            fine_of_padded = False

        X = handle["X"]
        encoding = dict(X.attrs).get("encoding-type")
        dense = isinstance(X, h5py.Dataset)
        if not dense and encoding != "csc_matrix":
            raise SystemExit(
                f"X is {encoding!r}; this reader handles csc_matrix, where each gene is one "
                "contiguous slice, and dense arrays, which are read in row blocks. A csr file "
                "would need its own path rather than a flag, since its indptr indexes cells."
            )

        sums = np.zeros((n_fine, len(columns)), dtype=np.float64)
        if dense:
            # No per-gene slice exists, so read row blocks at full width and narrow in memory.
            # The library sizes come from the same blocks when obs has no column for them, which
            # is why the full width is read rather than just the panel.
            panel_cols = np.asarray([var_col for _, var_col in columns])
            # ONE pass. A block carries the library sizes of its own rows, so reading the file
            # twice -- once to total and once to sum -- doubled the slowest part of the job for
            # nothing. The first version did that, and with no per-block log in the totals pass it
            # also looked like a job that had hung.
            if totals is not None:
                totals[totals <= 0] = 1.0
            for start in range(0, len(targets), args.row_block):
                block = np.asarray(X[start : start + args.row_block], dtype=np.float64)
                rows = np.arange(start, start + len(block))
                if totals is None:
                    block_totals = block.sum(axis=1)
                    block_totals[block_totals <= 0] = 1.0
                else:
                    block_totals = totals[rows]
                block_scale = args.target_sum / block_totals
                transformed = np.log1p(block[:, panel_cols] * block_scale[:, None])
                for out_col in range(len(columns)):
                    sums[:, out_col] += np.bincount(
                        fine_of[rows], weights=transformed[:, out_col], minlength=n_fine
                    )
                logger.info("  %d of %d cells", min(start + args.row_block, len(targets)),
                            len(targets))
        else:
            if totals is None:
                raise SystemExit(
                    f"this file has no {args.total_counts_col} column and a sparse matrix. "
                    "Summing library sizes here would need every gene's column, which is the one "
                    "thing the csc path exists to avoid; add the column or use a dense export."
                )
            totals[totals <= 0] = 1.0
            scale = args.target_sum / totals
            indptr = np.asarray(X["indptr"][:])
            data, indices = X["data"], X["indices"]
            for out_col, (_, var_col) in enumerate(columns):
                start, stop = int(indptr[var_col]), int(indptr[var_col + 1])
                if stop <= start:
                    continue
                rows = np.asarray(indices[start:stop])
                values = np.asarray(data[start:stop], dtype=np.float64)
                # log1p per value, before any summing. Doing it after would compute a different
                # quantity that would still look like an expression level.
                transformed = np.log1p(values * scale[rows])
                sums[:, out_col] = np.bincount(
                    fine_of[rows], weights=transformed, minlength=n_fine
                )
                if out_col % 500 == 0:
                    logger.info("  %d of %d panel genes", out_col, len(columns))

    if fine_of_padded:
        # Drop the bucket the excluded cells were sent to; it is not a group.
        sums = sums[:-1]
        n_fine -= 1
    fine_means = sums / np.maximum(fine_counts, 1.0)[:, None]
    if args.halves:
        # Fold the halves back together for the main effect, so the pooled answer is identical to
        # the one computed without --halves rather than merely close to it.
        means = (sums.reshape(n_groups, 2, -1).sum(axis=1)) / np.maximum(counts, 1.0)[:, None]
        half_means = [fine_means[0::2], fine_means[1::2]]
        half_counts = [fine_counts[0::2], fine_counts[1::2]]
    else:
        means = fine_means
        half_means = []
        half_counts = []

    # Effects, differenced within batch: a batch with perturbed cells but no controls is skipped
    # rather than differenced against a pooled control mean, which is the confound this avoids.
    is_control = group_target == args.control_label
    control_by_batch = {
        batch: means[i]
        for i, batch in enumerate(group_batch)
        if is_control[i] and counts[i] >= args.min_cells
    }
    logger.info(
        "controls in %d of %d batches", len(control_by_batch), len(np.unique(group_batch))
    )
    if not control_by_batch:
        # Fail on the actual cause. Without this the run died further down complaining that no
        # target had a batch carrying both its cells and controls, which reads as a batching
        # problem when it is really a label that matches nothing -- two jobs were spent on that.
        nearest = sorted(
            {t for t in group_target if t.lower().startswith(args.control_label[:3].lower())}
        )
        raise SystemExit(
            f"no cell has target {args.control_label!r}, so there are no controls to difference "
            f"against. This file's {args.target_col} holds {len(set(group_target))} values"
            + (f"; ones with a similar prefix: {nearest[:6]}" if nearest else "")
            + ". Read the control label out of the file rather than assuming it."
        )

    effects: dict[str, np.ndarray] = {}
    cells_behind: dict[str, int] = {}
    batches_behind: dict[str, int] = {}
    for target in sorted(set(group_target) - {args.control_label}):
        rows = np.flatnonzero((group_target == target) & (counts >= args.min_cells))
        usable = [i for i in rows if group_batch[i] in control_by_batch]
        if not usable:
            continue
        effects[target] = np.mean(
            [means[i] - control_by_batch[group_batch[i]] for i in usable], axis=0
        ).astype(np.float32)
        cells_behind[target] = int(counts[usable].sum())
        batches_behind[target] = len(usable)

    if not effects:
        raise SystemExit("no target had a batch carrying both its cells and controls")

    names = sorted(effects)
    behind = np.asarray([cells_behind[t] for t in names])
    print(f"\n{len(names)} targets with effects")
    print(
        f"cells behind each effect: median {int(np.median(behind))}, "
        f"min {behind.min()}, max {behind.max()}, {int(behind.sum())} used in total"
    )
    per_batch = np.asarray([batches_behind[t] for t in names])
    print(
        f"batches behind each effect: median {int(np.median(per_batch))}, "
        f"min {per_batch.min()}, max {per_batch.max()}"
    )

    extra: dict[str, np.ndarray] = {}
    if args.halves:
        for which, (hmeans, hcounts) in enumerate(zip(half_means, half_counts, strict=True)):
            control_half = {
                batch: hmeans[i]
                for i, batch in enumerate(group_batch)
                if is_control[i] and hcounts[i] >= 1
            }
            rows = []
            for target in names:
                usable = [
                    i
                    for i in np.flatnonzero((group_target == target) & (hcounts >= 1))
                    if group_batch[i] in control_half
                ]
                rows.append(
                    np.mean([hmeans[i] - control_half[group_batch[i]] for i in usable], axis=0)
                    if usable
                    else np.full(len(columns), np.nan)
                )
            extra[f"effects_half{which}"] = np.asarray(rows, dtype=np.float32)
        usable_both = np.isfinite(extra["effects_half0"]).all(axis=1) & np.isfinite(
            extra["effects_half1"]
        ).all(axis=1)
        print(f"both halves measurable for {int(usable_both.sum())} of {len(names)} targets")

    # The control profile itself, averaged over the batches that carry controls. Without it a
    # consumer can only reconstruct effects, and the metric then sees no baseline expression --
    # which is a DIFFERENT quantity from the one the cell-based pipeline scores, not the same
    # quantity measured better. Storing it lets the two be compared on purpose.
    control_profile = np.mean(list(control_by_batch.values()), axis=0).astype(np.float32)

    np.savez_compressed(
        args.out,
        **extra,
        control_mean=control_profile,
        effects=np.stack([effects[t] for t in names]),
        targets=np.asarray(names),
        genes=np.asarray([gene for gene, _ in columns]),
        n_cells=behind,
        n_batches=per_batch,
    )
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
