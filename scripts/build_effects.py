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
from pathlib import Path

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


def _cell_ids(handle: h5py.File) -> np.ndarray:
    """Each cell's identity, from whichever obs column anndata recorded as the index.

    Needed because several files can be one experiment and the same cell can appear in more than
    one of them, which has to be detected by identity rather than assumed from the row count.
    """
    obs = handle["obs"]
    name = obs.attrs.get("_index", "_index")
    if isinstance(name, bytes):
        name = name.decode()
    if name not in obs:
        raise SystemExit(
            f"obs has no index column {name!r}, so cells repeated across files cannot be "
            f"identified. It holds {sorted(obs)}. Pass --keep-duplicate-cells only if the files "
            "are known to be disjoint."
        )
    return _categorical(obs, str(name))


def _accumulate(
    X,
    *,
    path: str,
    columns: list[tuple[str, int]],
    fine_of: np.ndarray,
    n_fine: int,
    sums: np.ndarray,
    offset: int,
    n_rows: int,
    totals: np.ndarray | None,
    args,
) -> None:
    """Add one file's contribution to the running per-group sums.

    ``offset`` is where this file's cells begin in the concatenated obs, so a file's local row
    numbers map onto the global group ids. Three layouts are handled, and each is chosen for a
    different reason rather than by preference:

    * **csc** -- one contiguous slice per gene, so a panel reads only its own columns. Needs a
      library-size column, because summing them here would mean reading every gene's column, which
      is the one thing this layout is being used to avoid.
    * **csr** -- one contiguous slice per CELL, so a row block carries both the panel values and
      the library sizes of those rows. No counts column needed.
    * **dense** -- no slice of either kind, so row blocks are read at full width and narrowed in
      memory. The library sizes come from the same blocks.
    """
    encoding = dict(X.attrs).get("encoding-type")
    panel_cols = np.asarray([var_col for _, var_col in columns])

    if isinstance(X, h5py.Dataset):
        for start in range(0, n_rows, args.row_block):
            block = np.asarray(X[start : start + args.row_block], dtype=np.float64)
            rows = np.arange(offset + start, offset + start + len(block))
            if totals is None:
                block_totals = block.sum(axis=1)
                block_totals[block_totals <= 0] = 1.0
            else:
                block_totals = np.where(totals[rows] > 0, totals[rows], 1.0)
            transformed = np.log1p(block[:, panel_cols] * (args.target_sum / block_totals)[:, None])
            for out_col in range(len(columns)):
                sums[:, out_col] += np.bincount(
                    fine_of[rows], weights=transformed[:, out_col], minlength=n_fine
                )
            logger.info("  %s: %d of %d cells", Path(path).name,
                        min(start + args.row_block, n_rows), n_rows)
        return

    indptr = np.asarray(X["indptr"][:])
    data, indices = X["data"], X["indices"]

    if encoding == "csr_matrix":
        # The panel is a membership test per value here, not a slice: a row holds whichever genes
        # are non-zero in that cell, in column order, so there is no way to read only the panel.
        panel_position = np.full(int(max(panel_cols)) + 1, -1, dtype=np.int64)
        panel_position[panel_cols] = np.arange(len(panel_cols))
        for start in range(0, n_rows, args.row_block):
            stop = min(start + args.row_block, n_rows)
            lo, hi = int(indptr[start]), int(indptr[stop])
            if hi <= lo:
                continue
            cols = np.asarray(indices[lo:hi])
            values = np.asarray(data[lo:hi], dtype=np.float64)
            # Which cell each value belongs to, from the row boundaries of this block.
            bounds = indptr[start : stop + 1] - lo
            local_rows = np.repeat(np.arange(stop - start), np.diff(bounds))
            rows = local_rows + offset + start

            if totals is None:
                # Every gene's value for these cells is in hand, so the library sizes are exact.
                block_totals = np.bincount(local_rows, weights=values, minlength=stop - start)
                block_totals[block_totals <= 0] = 1.0
            else:
                block_totals = np.where(
                    totals[offset + start : offset + stop] > 0,
                    totals[offset + start : offset + stop],
                    1.0,
                )
            scale = args.target_sum / block_totals

            within = cols < len(panel_position)
            in_panel = np.zeros(len(cols), dtype=bool)
            in_panel[within] = panel_position[cols[within]] >= 0
            if not in_panel.any():
                continue
            out_cols = panel_position[cols[in_panel]]
            transformed = np.log1p(values[in_panel] * scale[local_rows[in_panel]])
            np.add.at(sums, (fine_of[rows[in_panel]], out_cols), transformed)
            logger.info("  %s: %d of %d cells", Path(path).name, stop, n_rows)
        return

    if encoding != "csc_matrix":
        raise SystemExit(
            f"{path}: X is {encoding!r}; this reader handles csc_matrix, csr_matrix and dense "
            "arrays."
        )
    if totals is None:
        raise SystemExit(
            f"{path} has no {args.total_counts_col} column and a csc matrix. Summing library "
            "sizes here would need every gene's column, which is the one thing the csc path "
            "exists to avoid; add the column or use a dense or csr export."
        )
    safe_totals = np.where(totals > 0, totals, 1.0)
    scale = args.target_sum / safe_totals
    for out_col, (_, var_col) in enumerate(columns):
        lo, hi = int(indptr[var_col]), int(indptr[var_col + 1])
        if hi <= lo:
            continue
        rows = np.asarray(indices[lo:hi]) + offset
        values = np.asarray(data[lo:hi], dtype=np.float64)
        # log1p per value, before any summing. Doing it after would compute a different quantity
        # that would still look like an expression level.
        transformed = np.log1p(values * scale[rows])
        sums[:, out_col] += np.bincount(fine_of[rows], weights=transformed, minlength=n_fine)
        if out_col % 500 == 0:
            logger.info("  %s: %d of %d panel genes", Path(path).name, out_col, len(columns))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "h5ad",
        nargs="+",
        help="one or more .h5ad files of ONE experiment. H1 ships as three; their obs are\n"
        "concatenated before the groups are factorised, so a perturbation spanning files is\n"
        "one group rather than three.",
    )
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
        "--targets",
        default=None,
        help="a JSON list restricting which perturbations get effects, controls always kept. The "
        "depth ladder needs the SAME genes at every rung, and which genes can reach the top rung "
        "is exactly what varies with the cap, so the set has to be named rather than derived.",
    )
    parser.add_argument(
        "--max-cells-per-target",
        type=int,
        default=0,
        help="keep at most this many cells per PERTURBED target, controls untouched. This is the "
        "depth ladder: H1 differs from the other lines in cell depth, perturbation count, batch "
        "count, gene set and dataset at once, so only varying depth inside one line isolates it.",
    )
    parser.add_argument(
        "--keep-duplicate-cells",
        action="store_true",
        help="do not drop cells that appear in more than one input file. Only for files known to "
        "be disjoint: the default is to read each cell once, because the VCC 2025 H1 line ships "
        "as three files that SHARE all 38,176 of their control cells.",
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

    handles = [h5py.File(path, "r") for path in args.h5ad]
    try:
        # Read every file's obs first, so the groups are factorised over ALL cells. Doing it per
        # file would give each file its own group ids and silently split a perturbation that spans
        # files -- which is exactly the H1 case, three files of one experiment.
        var = _categorical(handles[0]["var"], args.var_key)
        per_file_targets, per_file_batches, per_file_totals, row_counts = [], [], [], []
        for path, handle in zip(args.h5ad, handles, strict=True):
            other = _categorical(handle["var"], args.var_key)
            if list(other) != list(var):
                raise SystemExit(
                    f"{path} has a different var axis from {args.h5ad[0]} "
                    f"({len(other)} genes against {len(var)}); they cannot be read as one "
                    "experiment, since a column would mean a different gene in each."
                )
            obs = handle["obs"]
            file_targets = _categorical(obs, args.target_col)
            per_file_targets.append(file_targets)
            per_file_batches.append(
                _categorical(obs, args.batch_col)
                if args.batch_col
                else np.zeros(len(file_targets), dtype="<U1")
            )
            row_counts.append(len(file_targets))
            if args.total_counts_col in obs:
                per_file_totals.append(np.asarray(obs[args.total_counts_col][:], np.float64))
            else:
                per_file_totals.append(None)

        targets = np.concatenate(per_file_targets)
        batches = np.concatenate(per_file_batches)
        totals = (
            np.concatenate(per_file_totals)
            if all(t is not None for t in per_file_totals)
            else None
        )
        if totals is None:
            logger.info(
                "no %s column; library sizes will be summed from the matrix",
                args.total_counts_col,
            )
        elif totals.shape[0] != targets.shape[0]:
            raise SystemExit(
                f"{args.total_counts_col} has {totals.shape[0]} values for "
                f"{targets.shape[0]} cells"
            )
        if len(args.h5ad) > 1:
            logger.info(
                "%d files, %s cells: %s",
                len(args.h5ad),
                f"{len(targets):,}",
                ", ".join(
                    f"{Path(f).name}={n:,}"
                    for f, n in zip(args.h5ad, row_counts, strict=True)
                ),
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
        logger.info(
            "%d cells, %d distinct (target, batch) groups, %d targets, %d batches",
            len(targets),
            n_groups,
            len(np.unique(targets)),
            len(np.unique(batches)),
        )

        # A cell that appears in several input files is read ONCE. The VCC 2025 H1 line ships as
        # three files that share all 38,176 of their control cells, so a plain concatenation reads
        # every control three times.
        #
        # The per-batch control MEAN survives that -- identical cells counted equally give the
        # same mean, and H1's control batch labels agree across all three files, so the effects
        # themselves were right. The HALVES do not survive it. They are assigned by alternating
        # position within a group, which is independent only if each cell appears once; with every
        # control tripled, 32 of H1's 48 control batches have an odd row count and the same control
        # cell lands in BOTH halves. The halves then share control noise and agree better than
        # they should, so the split-half ceiling comes out too high -- and the ceiling is the
        # number that decides whether a line's benchmark can resolve anything at all.
        pre_drop: list[np.ndarray] = []
        if len(args.h5ad) > 1 and not args.keep_duplicate_cells:
            cell_ids = np.concatenate([_cell_ids(handle) for handle in handles])
            _, first_copy = np.unique(cell_ids, return_index=True)
            repeated = np.ones(len(cell_ids), dtype=bool)
            repeated[first_copy] = False
            if repeated.any():
                # A repeated id must really be the same cell. If two files disagree about a cell's
                # target or batch then the ids are not unique across files -- obs indices numbered
                # from zero in each file look exactly like shared cells -- and dropping the later
                # copies would silently delete real data. Refuse instead.
                order = np.argsort(cell_ids, kind="stable")
                grouped = cell_ids[order]
                same = np.flatnonzero(grouped[1:] == grouped[:-1])
                clash = [
                    str(grouped[i])
                    for i in same
                    if targets[order[i]] != targets[order[i + 1]]
                    or batches[order[i]] != batches[order[i + 1]]
                ]
                if clash:
                    raise SystemExit(
                        f"{len(clash)} cell ids repeat across these files while disagreeing about "
                        f"their target or batch, e.g. {clash[:5]}. That is not one cell read "
                        "twice, so the obs indices are not unique across the files and dropping "
                        "the later copies would delete real cells. Give the files unique cell "
                        "ids, or pass --keep-duplicate-cells if they are known to be disjoint "
                        "(note that the halves, and so the split-half ceiling, are only "
                        "independent when each cell is read once)."
                    )
                pre_drop.append(np.flatnonzero(repeated))
                logger.info(
                    "%d of %d rows are cells repeated across files; keeping one copy of each, "
                    "for %d distinct cells",
                    int(repeated.sum()),
                    len(cell_ids),
                    len(first_copy),
                )

        # Halves are assigned per cell WITHIN its group, so each half of a perturbation is
        # differenced against the matching half of that batch's controls and the two are fully
        # independent. Alternating by position within the group keeps the halves equal in size
        # even for a group of three cells, where a coin flip often would not.
        if args.halves:
            # Repeated cells are parked in a bucket past the real groups BEFORE the alternation,
            # not merely dropped afterwards: left in, they would consume parity positions and the
            # two halves of a group would no longer be disjoint sets of cells.
            eligible = np.ones(len(group_of), dtype=bool)
            if pre_drop:
                eligible[np.concatenate(pre_drop)] = False
            order = np.argsort(np.where(eligible, group_of, n_groups), kind="stable")
            half = np.empty(len(group_of), dtype=np.int64)
            half[order] = np.arange(len(order)) % 2
            fine_of = group_of * 2 + half
            n_fine = n_groups * 2
            fine_counts = np.bincount(fine_of, minlength=n_fine).astype(np.float64)
        else:
            fine_of = group_of
            n_fine = n_groups
            fine_counts = counts

        drop_rows: list[np.ndarray] = list(pre_drop)
        if args.targets:
            wanted = set(read_gene_list(args.targets) or [])
            if not wanted:
                raise SystemExit(f"{args.targets} holds no list")
            keep_target = np.isin(targets, list(wanted)) | (targets == args.control_label)
            if not keep_target.any():
                raise SystemExit(
                    f"none of {args.targets}'s {len(wanted)} perturbations is in this file"
                )
            drop_rows.append(np.flatnonzero(~keep_target))
            logger.info(
                "restricted to %d of %d named perturbations, plus controls",
                len(set(targets[keep_target]) - {args.control_label}),
                len(wanted),
            )

        if args.max_cells_per_target:
            # Per target, not per (target, batch): the depth of an EFFECT is how many of that
            # perturbation's cells stand behind it, however they are spread over batches. Capping
            # per group would make the cap depend on how many batches a perturbation happens to
            # appear in, which is the thing being held fixed.
            rng = np.random.default_rng(0)
            kept_total = 0
            for target in np.unique(targets):
                if target == args.control_label:
                    continue
                rows = np.flatnonzero(targets == target)
                if len(rows) > args.max_cells_per_target:
                    drop_rows.append(rng.permutation(rows)[args.max_cells_per_target :])
                    kept_total += args.max_cells_per_target
                else:
                    kept_total += len(rows)
            logger.info(
                "perturbed cells capped at %d per target: %d kept",
                args.max_cells_per_target,
                kept_total,
            )

        if args.max_control_cells:
            control_rows = np.flatnonzero(targets == args.control_label)
            if len(control_rows) > args.max_control_cells:
                dropped = np.random.default_rng(0).permutation(control_rows)[
                    args.max_control_cells :
                ]
                drop_rows.append(dropped)
                logger.info(
                    "controls subsampled from %d to %d cells",
                    len(control_rows),
                    args.max_control_cells,
                )

        if drop_rows:
            keep_mask = np.ones(len(targets), dtype=bool)
            keep_mask[np.concatenate(drop_rows)] = False
        else:
            keep_mask = None

        if keep_mask is not None:
            # The excluded cells go to a bucket past the real groups, which is dropped below, so
            # they leave no trace rather than being averaged in with weight zero.
            fine_of = np.where(keep_mask, fine_of, n_fine)
            fine_of_padded = True
            n_fine = n_fine + 1
            fine_counts = np.bincount(fine_of, minlength=n_fine).astype(np.float64)[:-1]
            counts = np.bincount(
                np.where(keep_mask, group_of, n_groups), minlength=n_groups + 1
            ).astype(np.float64)[:-1]
        else:
            fine_of_padded = False

        sums = np.zeros((n_fine, len(columns)), dtype=np.float64)
        offset = 0
        for path, handle, n_rows in zip(args.h5ad, handles, row_counts, strict=True):
            _accumulate(
                handle["X"],
                path=path,
                columns=columns,
                fine_of=fine_of,
                n_fine=n_fine,
                sums=sums,
                offset=offset,
                n_rows=n_rows,
                totals=totals,
                args=args,
            )
            offset += n_rows
    finally:
        for handle in handles:
            handle.close()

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
