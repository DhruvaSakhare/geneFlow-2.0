#!/usr/bin/env python
"""Pick a gene panel from a line's CONTROL cells: the genes that line actually expresses.

Dhruva's point, and it decides what every score in this project means. A panel of highly variable
genes is chosen partly for responding to perturbation, and `_population_matrix` stacks control and
perturbed cells before selecting, so some of the variance doing the selecting is the very signal
the arms are then scored on. Choosing from controls alone cannot see a perturbation at all, so the
panel is a property of the cell line rather than of the experiment.

It also changes what a correlation means. Over the full axis most genes are zero in nearly every
cell, and a prediction scores well by getting the zeros right, so delta Pearson rises without the
prediction improving. Restricting to genes the line really expresses removes that free credit.

The threshold is a parameter and is recorded in the output, because "expressed" is a choice and a
panel built at one threshold is not the panel built at another.

    python scripts/expressed_panel.py --h5ad kolf.h5ad --control-label NTC \
        --target-col gene_target --min-fraction 0.05 --out kolf_expressed.json
    python scripts/expressed_panel.py --xatlas-root /work3/.../xatlas_orion --context HCT116 \
        --min-fraction 0.05 --out hct116_expressed.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("expressed_panel")


def _strings(values) -> np.ndarray:
    return np.asarray([v.decode() if isinstance(v, bytes) else str(v) for v in values])


def detected_in_h5ad(
    path: str, *, target_col: str, control_label: str, var_key: str, row_block: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-gene count of control cells with a non-zero value, plus the gene names.

    Counts DETECTION, not expression level: a gene present at one count in many cells is expressed
    by this line, while a gene with a large value in two cells is not, and a mean would rank those
    the same way.
    """
    import h5py

    from scripts.build_effects import _categorical

    with h5py.File(path, "r") as handle:
        targets = _categorical(handle["obs"], target_col)
        var = handle["var"]
        name = var_key if var_key in var else var.attrs.get("_index", "_index")
        if isinstance(name, bytes):
            name = name.decode()
        # Through _categorical, not a plain read: GSE264667 stores var/gene_name as integer codes
        # with the names in var/__categories/gene_name, so reading it directly gives a panel of
        # '4230' and '5304'. That is not an error here -- a panel of numbers is a valid gene list,
        # and it only surfaces one step later as "none of the panel's genes are in this file's var".
        genes = _categorical(var, name if name in var else "_index")

        is_control = targets == control_label
        if not is_control.any():
            raise SystemExit(
                f"no cell in {path} has {target_col} == {control_label!r}; the panel would be "
                f"chosen from nothing. Values present: {sorted(set(targets))[:8]}"
            )
        control_rows = np.flatnonzero(is_control)
        counts = np.zeros(len(genes), dtype=np.int64)
        X = handle["X"]
        encoding = dict(X.attrs).get("encoding-type")

        if isinstance(X, h5py.Dataset):
            for start in range(0, len(targets), row_block):
                block = np.asarray(X[start : start + row_block])
                mask = is_control[start : start + len(block)]
                if mask.any():
                    counts += (block[mask] != 0).sum(axis=0)
        elif encoding == "csr_matrix":
            indptr = np.asarray(X["indptr"][:])
            for row in control_rows:
                lo, hi = int(indptr[row]), int(indptr[row + 1])
                if hi > lo:
                    values = np.asarray(X["data"][lo:hi])
                    cols = np.asarray(X["indices"][lo:hi])
                    np.add.at(counts, cols[values != 0], 1)
        elif encoding == "csc_matrix":
            indptr = np.asarray(X["indptr"][:])
            control_set = np.zeros(len(targets), dtype=bool)
            control_set[control_rows] = True
            for col in range(len(genes)):
                lo, hi = int(indptr[col]), int(indptr[col + 1])
                if hi <= lo:
                    continue
                rows = np.asarray(X["indices"][lo:hi])
                values = np.asarray(X["data"][lo:hi])
                counts[col] = int((control_set[rows] & (values != 0)).sum())
        else:
            raise SystemExit(f"{path} stores X as {encoding!r}, which this script cannot read")
    return genes, counts, len(control_rows)


def detected_in_xatlas(
    root: str, *, context: str, control_label: str | None
) -> tuple[np.ndarray, np.ndarray, int]:
    """The same count for X-Atlas parquet, where each cell is a token list rather than a row."""
    import pyarrow.parquet as pq

    base = Path(root)
    meta = pq.read_table(base / "metadata" / "gene_metadata.parquet").to_pydict()
    token_to_row = {int(t): i for i, t in enumerate(meta["gene_token_id"])}
    genes = np.asarray([str(g) for g in meta["gene_name"]])
    counts = np.zeros(len(genes), dtype=np.int64)

    files = sorted((base / "data").glob(f"{context}_Batch*.parquet"))
    if not files:
        raise SystemExit(f"no {context} parquet under {base / 'data'}")
    if control_label is None:
        labels = pq.read_table(files[0], columns=["gene_target"]).column(0).to_pylist()
        guesses = sorted({str(v) for v in labels if "targeting" in str(v).lower()})
        if len(guesses) != 1:
            raise SystemExit(
                f"could not identify the control label from {files[0].name}; candidates "
                f"{guesses}. Pass --control-label rather than letting it be guessed."
            )
        control_label = guesses[0]
        logger.info("control label read from the data: %r", control_label)

    seen = 0
    for n, path in enumerate(files):
        table = pq.read_table(path, columns=["gene_target", "gene_token_id", "gene_expression"])
        who = table.column("gene_target").to_pylist()
        tokens = table.column("gene_token_id").to_pylist()
        values = table.column("gene_expression").to_pylist()
        for row, label in enumerate(who):
            if str(label) != control_label:
                continue
            seen += 1
            present = np.asarray(
                [token_to_row[int(t)] for t, v in zip(tokens[row], values[row], strict=True) if v]
            )
            if len(present):
                np.add.at(counts, present, 1)
        if n % 25 == 0:
            logger.info("%s: %d/%d files, %d control cells", context, n + 1, len(files), seen)
    if not seen:
        raise SystemExit(f"no cell had gene_target == {control_label!r}")
    return genes, counts, seen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", default=None)
    parser.add_argument("--xatlas-root", default=None)
    parser.add_argument("--context", default="HCT116", help="X-Atlas line")
    parser.add_argument("--target-col", default="gene_target")
    parser.add_argument("--control-label", default=None)
    parser.add_argument("--var-key", default="_index")
    parser.add_argument("--row-block", type=int, default=20000)
    parser.add_argument(
        "--min-fraction",
        type=float,
        default=0.05,
        help="keep a gene detected in at least this fraction of the line's CONTROL cells. "
        "Recorded in the output, because a panel built at one threshold is not the panel built "
        "at another and a table that does not say which it used cannot be compared with anything.",
    )
    parser.add_argument("--max-genes", type=int, default=0, help="0 for no limit")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    configure_logging()

    if bool(args.h5ad) == bool(args.xatlas_root):
        raise SystemExit("pass exactly one of --h5ad and --xatlas-root")

    if args.h5ad:
        if not args.control_label:
            raise SystemExit("--control-label is required for an h5ad; it is not guessable")
        genes, counts, n_control = detected_in_h5ad(
            args.h5ad,
            target_col=args.target_col,
            control_label=args.control_label,
            var_key=args.var_key,
            row_block=args.row_block,
        )
        source = args.h5ad
    else:
        genes, counts, n_control = detected_in_xatlas(
            args.xatlas_root, context=args.context, control_label=args.control_label
        )
        source = f"{args.xatlas_root}:{args.context}"

    fraction = counts / float(n_control)
    keep = np.flatnonzero(fraction >= args.min_fraction)
    order = keep[np.argsort(-fraction[keep])]
    if args.max_genes and len(order) > args.max_genes:
        logger.info(
            "%d genes pass the threshold; keeping the %d most widely detected",
            len(order),
            args.max_genes,
        )
        order = order[: args.max_genes]
    panel = sorted({str(genes[i]) for i in order})
    if not panel:
        raise SystemExit(
            f"no gene is detected in {args.min_fraction:.1%} of {n_control} control cells; the "
            f"most widely detected reaches {fraction.max():.1%}. Lower --min-fraction."
        )

    print(f"\n{source}: {n_control} control cells over {len(genes)} genes")
    for cut in (0.01, 0.05, 0.1, 0.25, 0.5, 0.9):
        passing = int((fraction >= cut).sum())
        print(f"  detected in >= {cut:>5.0%} of control cells: {passing} genes")
    print(f"\npanel: {len(panel)} genes at a threshold of {args.min_fraction:.1%}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(
            {
                "genes": panel,
                "source": source,
                "control_cells": int(n_control),
                "min_fraction": args.min_fraction,
                "selected_from": "control cells only",
            },
            indent=1,
        )
    )
    logger.info("wrote %s: %d genes", args.out, len(panel))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
