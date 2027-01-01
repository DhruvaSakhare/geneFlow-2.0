#!/usr/bin/env python
"""Embed EVERY cell of one line, rather than a sample of it. Runs on the cluster, CPU only.

``describe_line.py`` summarises all cells but embeds a sample, because a UMAP wants its input in
memory. This script removes that sample. The trick is that everything between the counts and the
principal components is a per-entry transform followed by one matrix product, so the projection can
be streamed:

    pc = (log1p(x / total * 1e4) - mean) @ components.T

``x`` enters one block at a time, nothing but 50 numbers per cell is kept, and the genes, the
components and the cell-cycle reference set are fixed beforehand on a sample large enough that
enlarging it would not move them. Blocks are rows where the file is row-readable and COLUMNS where
it is not: KOLF2.1J is a column-compressed matrix of 7.9 billion values, and reading rows out of it
would mean reading all of them.

Writes ``<line>_umap.npz`` in the same shape ``plot_datasets.py`` already reads, with the labels
stored as codes and names so that four million strings do not have to be.

    python scripts/figures/embed_all.py kolf --raw RAW --effects EFFECTS --out OUT
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

from scripts.build_effects import _categorical, _cell_ids
from scripts.figures.describe_line import (
    G2M_GENES,
    S_GENES,
    categorical_share,
    linear_share,
    neighbour_enrichment,
    strongest_targets,
)
from scripts.figures.lines import LINES, Line

START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.0f}s] {message}", flush=True)


# ---------------------------------------------------------------- the basis, fixed on a sample


def sample_rows(unique: np.ndarray, size: int, blocks: int, rng) -> np.ndarray:
    """Row numbers for the basis sample, drawn as whole blocks.

    Blocks rather than single cells because a block is one contiguous read where a cell is a seek.
    Enough of them, spread over the file, that no run of cells carries the gene choice.
    """
    rows = np.flatnonzero(unique)
    if len(rows) <= size:
        return rows
    width = max(size // blocks, 1)
    starts = rng.choice(max(len(rows) - width, 1), min(blocks, len(rows) // width), replace=False)
    picked = np.concatenate([rows[s : s + width] for s in np.sort(starts)])
    return np.unique(picked)


def cycle_reference(means: np.ndarray, genes: np.ndarray, wanted: list[int],
                    ctrl: int = 50, n_bins: int = 25, rng=None) -> np.ndarray:
    """Expression-matched reference genes for a gene set -- scanpy's rule, fixed once.

    ``score_genes`` bins every gene by its average expression and draws ``ctrl`` reference genes
    from each bin the set occupies. Here the bins come from the sample, so the same reference set
    serves every block instead of being redrawn per block.
    """
    order = np.argsort(means)
    bins = np.zeros(len(means), dtype=int)
    bins[order] = np.minimum(np.arange(len(means)) * n_bins // len(means), n_bins - 1)
    out: list[int] = []
    for b in np.unique(bins[wanted]):
        pool = np.setdiff1d(np.flatnonzero(bins == b), wanted)
        n = int((bins[wanted] == b).sum()) * ctrl
        out.append(rng.choice(pool, min(n, len(pool)), replace=False))
    return np.unique(np.concatenate(out)) if out else np.array([], dtype=int)


def fit_basis(matrix, symbols, n_genes: int, seed: int) -> dict:
    """Variable genes, the principal components, and the cell-cycle gene and reference sets."""
    import anndata as ad
    import scanpy as sc
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(seed)
    adata = ad.AnnData(matrix.astype(np.float32))
    adata.var_names = np.where(symbols == "", np.arange(len(symbols)).astype(str), symbols)
    adata.var_names_make_unique()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    named = symbols != ""
    chosen = sc.pp.highly_variable_genes(adata[:, named], n_top_genes=n_genes, inplace=False)
    hvg = np.flatnonzero(named)[chosen["highly_variable"].to_numpy()]

    picked = adata.X[:, hvg]
    values = np.asarray(picked.todense() if sp.issparse(picked) else picked)
    pca = PCA(50, random_state=seed).fit(values)
    say(f"{len(hvg)} variable genes, {pca.explained_variance_ratio_.sum():.1%} of their variance")

    means = np.asarray(adata.X.mean(axis=0)).ravel()
    names = np.asarray(adata.var_names)
    sets, references = [], []
    for genes in (S_GENES, G2M_GENES):
        want = np.flatnonzero(np.isin(names, genes))
        sets.append(want)
        references.append(cycle_reference(means, names, list(want), rng=rng))
    say(f"cell cycle: {len(sets[0])} S and {len(sets[1])} G2/M genes, "
        f"{len(references[0])} and {len(references[1])} reference genes")
    return {
        "hvg": hvg, "components": pca.components_.astype(np.float32),
        "offset": -(pca.mean_ @ pca.components_.T).astype(np.float32),
        "share": float(pca.explained_variance_ratio_.sum()),
        "cycle": sets, "reference": references,
    }


def columns_needed(basis: dict, width: int) -> np.ndarray:
    return np.unique(np.concatenate([basis["hvg"], *basis["cycle"], *basis["reference"]]))


# ---------------------------------------------------------------- the streaming projection


def normalise(block, totals: np.ndarray):
    """Counts per 10,000 and log1p, on whatever the file hands over. Empty cells stay zero."""
    scale = np.where(totals > 0, 1e4 / np.maximum(totals, 1), 0.0).astype(np.float32)
    if sp.issparse(block):
        block = sp.csr_matrix(block, dtype=np.float32, copy=True)
        block.data = np.log1p(block.data * np.repeat(scale, np.diff(block.indptr)))
        return block
    return np.log1p(np.asarray(block, dtype=np.float32) * scale[:, None])


class Projection:
    """Accumulates 50 components and two cell-cycle scores for every cell, block by block."""

    def __init__(self, basis: dict, n: int, width: int):
        self.basis = basis
        self.n = n
        self.pcs = np.zeros((n, 50), dtype=np.float32)
        self.cycle = np.zeros((n, 2), dtype=np.float32)
        # Where each needed column sits in the component matrix, or -1.
        self.place = np.full(width, -1)
        self.place[basis["hvg"]] = np.arange(len(basis["hvg"]))
        self.sets = []
        for genes, reference in zip(basis["cycle"], basis["reference"], strict=True):
            weight = np.zeros(width, dtype=np.float32)
            if len(genes):
                weight[genes] = 1 / len(genes)
            if len(reference):
                weight[reference] = -1 / len(reference)
            self.sets.append(sp.csr_matrix(weight.reshape(-1, 1)))

    def add_rows(self, rows: np.ndarray, block, totals: np.ndarray) -> None:
        """One block of cells, over the whole gene axis. Dense or sparse, as the file stores it."""
        block = normalise(block, totals)
        self.pcs[rows] = block[:, self.basis["hvg"]] @ self.basis["components"].T
        for i, weights in enumerate(self.sets):
            product = block @ weights
            self.cycle[rows, i] = np.asarray(
                product.toarray() if sp.issparse(product) else product).ravel()

    def add_columns(self, columns: np.ndarray, block, totals: np.ndarray) -> None:
        """One group of genes, over every cell. ``block`` is cells x len(columns)."""
        block = normalise(block, totals)
        here = self.place[columns]
        if (here >= 0).any():
            keep = np.flatnonzero(here >= 0)
            self.pcs += block[:, keep] @ self.basis["components"][:, here[keep]].T
        for i, weights in enumerate(self.sets):
            part = weights[columns]
            if part.nnz:
                product = block @ part
                self.cycle[:, i] += np.asarray(
                    product.toarray() if sp.issparse(product) else product).ravel()

    def finish(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.pcs += self.basis["offset"]
        phase = np.where(
            (self.cycle.max(axis=1) <= 0), "G1",
            np.where(self.cycle[:, 0] >= self.cycle[:, 1], "S", "G2M"))
        return self.pcs, self.cycle, phase.astype(str)


# ---------------------------------------------------------------- readers


def open_all(line: Line, paths: list[Path]) -> tuple[list, dict, np.ndarray, np.ndarray]:
    handles = [h5py.File(p, "r") for p in paths]
    symbols = _categorical(handles[0]["var"], line.symbols)
    obs = {}
    for name in {line.target, line.batch, line.channel, line.umi} - {None}:
        obs[name] = np.concatenate([_categorical(h["obs"], name) for h in handles])
    n = len(obs[line.target])
    unique = np.ones(n, dtype=bool)
    if len(handles) > 1:
        ids = np.concatenate([_cell_ids(h) for h in handles])
        unique[:] = False
        unique[np.unique(ids, return_index=True)[1]] = True
        say(f"{n - unique.sum():,} cells repeated across files, kept once")
    return handles, obs, symbols, unique


def read_sample_h5ad(handles, rows: np.ndarray):
    """The basis sample. Rows come in blocks, so each read is contiguous."""
    parts, offset = [], 0
    for h in handles:
        X = h["X"]
        dense = isinstance(X, h5py.Dataset)
        size = X.shape[0] if dense else int(X.attrs["shape"][0])
        here = rows[(rows >= offset) & (rows < offset + size)] - offset
        offset += size
        if not len(here):
            continue
        if dense:
            for lo, hi in runs(here):
                parts.append(np.asarray(X[lo:hi])[here[(here >= lo) & (here < hi)] - lo])
        elif X.attrs["encoding-type"] == "csr_matrix":
            indptr = X["indptr"][:].astype(np.int64)
            for lo, hi in runs(here):
                a, b = indptr[lo], indptr[hi]
                part = sp.csr_matrix(
                    (X["data"][a:b], X["indices"][a:b], indptr[lo : hi + 1] - a),
                    shape=(hi - lo, int(X.attrs["shape"][1])))
                parts.append(part[here[(here >= lo) & (here < hi)] - lo])
        else:
            raise SystemExit("sample a column-compressed matrix with read_sample_csc")
    if all(isinstance(part, np.ndarray) for part in parts):
        return np.vstack(parts)
    return sp.vstack([sp.csr_matrix(part) for part in parts], format="csr")


def runs(rows: np.ndarray, gap: int = 64) -> list[tuple[int, int]]:
    """Contiguous-enough stretches of ``rows``, so a block sample is read as a few slices."""
    out, start, last = [], rows[0], rows[0]
    for r in rows[1:]:
        if r - last > gap:
            out.append((int(start), int(last) + 1))
            start = r
        last = r
    out.append((int(start), int(last) + 1))
    return out


def read_sample_csc(X, rows: np.ndarray, width: int, step: int = 2000):
    """The basis sample out of a column-compressed matrix: every value is read once, few kept."""
    indptr = X["indptr"][:].astype(np.int64)
    position = np.full(int(X.attrs["shape"][0]), -1)
    position[rows] = np.arange(len(rows))
    out_rows, out_cols, out_values = [], [], []
    for lo in range(0, width, step):
        hi = min(lo + step, width)
        a, b = indptr[lo], indptr[hi]
        cell = X["indices"][a:b]
        value = X["data"][a:b]
        column = np.repeat(np.arange(lo, hi), np.diff(indptr[lo : hi + 1]))
        keep = np.flatnonzero(position[cell] >= 0)
        out_rows.append(position[cell[keep]])
        out_cols.append(column[keep])
        out_values.append(value[keep])
        say(f"  sample: {hi:,} of {width:,} genes")
    return sp.csr_matrix(
        (np.concatenate(out_values), (np.concatenate(out_rows), np.concatenate(out_cols))),
        shape=(len(rows), width))


def stream_h5ad_rows(handles, line: Line, unique, totals, project: Projection, block: int):
    offset = 0
    for h in handles:
        X = h["X"]
        dense = isinstance(X, h5py.Dataset)
        size = X.shape[0] if dense else int(X.attrs["shape"][0])
        indptr = None if dense else X["indptr"][:].astype(np.int64)
        for start in range(0, size, block):
            stop = min(start + block, size)
            if dense:
                part = np.asarray(X[start:stop])
            else:
                a, b = indptr[start], indptr[stop]
                part = sp.csr_matrix(
                    (X["data"][a:b], X["indices"][a:b], indptr[start : stop + 1] - a),
                    shape=(stop - start, int(X.attrs["shape"][1])))
            rows = np.arange(offset + start, offset + stop)
            keep = unique[rows]
            total = np.asarray(part.sum(axis=1)).ravel().astype(float)
            totals[rows[keep]] = total[keep]
            project.add_rows(rows[keep], part[keep], total[keep])
            say(f"  {offset + stop:,} cells projected")
        offset += size


def stream_h5ad_columns(X, columns: np.ndarray, totals, project: Projection, group: int):
    """Column-compressed: read only the genes the basis needs, in groups."""
    indptr = X["indptr"][:].astype(np.int64)
    n = int(X.attrs["shape"][0])
    for lo in range(0, len(columns), group):
        want = columns[lo : lo + group]
        rows, cols, values = [], [], []
        for i, c in enumerate(want):
            a, b = indptr[c], indptr[c + 1]
            if b > a:
                rows.append(X["indices"][a:b])
                cols.append(np.full(b - a, i))
                values.append(X["data"][a:b])
        part = sp.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n, len(want)))
        project.add_columns(want, part, totals)
        say(f"  {min(lo + group, len(columns)):,} of {len(columns):,} genes projected")


def read_parquet_obs(line: Line, paths: list[Path]):
    import pyarrow.parquet as pq

    columns = [line.target, line.batch, "total_counts"]
    frames = [pq.read_table(p, columns=columns).to_pandas() for p in paths]
    obs = {c: np.concatenate([f[c].to_numpy() for f in frames]) for c in columns}
    obs = {k: (v.astype(str) if v.dtype == object else v) for k, v in obs.items()}
    return obs, [len(f) for f in frames]


def parquet_block(path: Path, rows: np.ndarray, width: int):
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["gene_token_id", "gene_expression"])
    if rows is not None:
        table = table.take(rows)
    token = table.column("gene_token_id").combine_chunks()
    value = table.column("gene_expression").combine_chunks()
    lengths = np.asarray(token.value_lengths())
    return sp.csr_matrix(
        (np.asarray(value.flatten(), dtype=np.float32), np.asarray(token.flatten()),
         np.r_[0, np.cumsum(lengths)]), shape=(len(lengths), width))


# ---------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("line", choices=sorted(LINES))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--effects", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=200_000, help="cells behind the basis")
    parser.add_argument("--sample-bytes", type=float, default=4e9,
                        help="memory the basis sample may take where the file stores X dense")
    parser.add_argument("--blocks", type=int, default=400, help="blocks the sample is drawn in")
    parser.add_argument("--genes", type=int, default=2000)
    parser.add_argument("--block", type=int, default=50_000, help="cells projected at a time")
    parser.add_argument("--group", type=int, default=250, help="genes projected at a time (csc)")
    parser.add_argument("--max-cells", type=int, default=0, help="0 embeds every cell")
    parser.add_argument("--seed-umap", choices=("auto", "yes", "no"), default="auto",
                        help="auto seeds lines up to 400,000 cells; a fixed seed runs on one core")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    line = LINES[args.line]
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    paths = [p for pattern in line.cells for p in sorted(args.raw.glob(pattern))]
    if not paths:
        raise SystemExit(f"no files match {line.cells} under {args.raw}")
    strong = strongest_targets(args.effects / line.effects, 3)
    say(f"{line.label}: {len(paths)} file(s), strongest {strong}")

    parquet = paths[0].suffix == ".parquet"
    if parquet:
        import pyarrow.parquet as pq

        meta = pq.read_table(args.raw / "xatlas_orion/metadata/gene_metadata.parquet").to_pandas()
        width = int(meta["gene_token_id"].max()) + 1
        symbols = np.full(width, "", dtype=object)
        symbols[meta["gene_token_id"]] = meta["gene_name"].astype(str)
        symbols = symbols.astype(str)
        obs, sizes = read_parquet_obs(line, paths)
        handles, unique = [], np.ones(len(obs[line.target]), dtype=bool)
    else:
        handles, obs, symbols, unique = open_all(line, paths)
        width = len(symbols)
    n = len(obs[line.target])

    if args.max_cells and unique.sum() > args.max_cells:
        drop = np.flatnonzero(unique)
        keep = rng.choice(drop, args.max_cells, replace=False)
        unique = np.zeros(n, dtype=bool)
        unique[keep] = True
        say(f"capped at {args.max_cells:,} cells")
    say(f"{unique.sum():,} cells of {n:,} rows, {width:,} genes on the axis")

    # ---- the basis
    # A dense file hands over every zero as well, so on a wide axis the sample is sized by the
    # memory it takes rather than by a round number of cells. H1 is 18,080 genes wide, and
    # 160,000 of its cells densely is 11.5 GB before scanpy copies it.
    size = args.sample
    if not parquet and isinstance(handles[0]["X"], h5py.Dataset):
        size = min(size, max(int(args.sample_bytes // (4 * width)), 20_000))
        if size < args.sample:
            say(f"basis sample held to {size:,} cells: {width:,} genes stored dense")
    rows = sample_rows(unique, size, args.blocks, rng)
    say(f"basis sample: {len(rows):,} cells in up to {args.blocks} blocks")
    if parquet:
        per_file = np.cumsum([0, *sizes])
        parts = []
        for i, path in enumerate(paths):
            here = rows[(rows >= per_file[i]) & (rows < per_file[i + 1])] - per_file[i]
            if len(here):
                parts.append(parquet_block(path, here, width))
        sample = sp.vstack(parts, format="csr")
    elif isinstance(handles[0]["X"], h5py.Group) and \
            handles[0]["X"].attrs["encoding-type"] == "csc_matrix":
        sample = read_sample_csc(handles[0]["X"], rows, width)
    else:
        sample = read_sample_h5ad(handles, rows)
    say(f"basis sample read: {sample.shape}")
    basis = fit_basis(sample, symbols, args.genes, args.seed)
    del sample

    # ---- every cell
    project = Projection(basis, n, width)
    totals = np.zeros(n)
    if parquet:
        per_file = np.cumsum([0, *sizes])
        for i, path in enumerate(paths):
            block = parquet_block(path, None, width)
            rows_here = np.arange(per_file[i], per_file[i + 1])
            keep = unique[rows_here]
            total = obs["total_counts"][rows_here].astype(float)
            totals[rows_here] = total
            project.add_rows(rows_here[keep], block[keep], total[keep])
            say(f"  {per_file[i + 1]:,} of {n:,} cells projected ({path.name})")
    elif isinstance(handles[0]["X"], h5py.Group) and \
            handles[0]["X"].attrs["encoding-type"] == "csc_matrix":
        totals = obs[line.umi].astype(float)
        stream_h5ad_columns(handles[0]["X"], columns_needed(basis, width), totals, project,
                            args.group)
    else:
        stream_h5ad_rows(handles, line, unique, totals, project, args.block)
    pcs, cycle, phase = project.finish()
    say("projection done")

    # ---- the embedding, and the statistics that come off it
    from umap import UMAP

    keep = np.flatnonzero(unique)
    inner = pcs[keep]
    seeded = len(keep) <= 400_000 if args.seed_umap == "auto" else args.seed_umap == "yes"
    # Not -1: umap would ask numba for every core on the node, while NUMBA_NUM_THREADS holds it to
    # the cores the job was given. K562 genome-wide segfaulted twice in the layout on that
    # mismatch; the job's own thread count is the number to use.
    threads = int(os.environ.get("NUMBA_NUM_THREADS") or 0) or -1
    say(f"umap on {len(keep):,} cells, seeded={seeded}, threads={1 if seeded else threads}")
    reducer = UMAP(n_neighbors=15, min_dist=0.3,
                   random_state=args.seed if seeded else None,
                   n_jobs=1 if seeded else threads, verbose=False)
    picture = reducer.fit_transform(inner)
    say(f"umap done on {len(keep):,} cells (seeded={seeded})")

    neighbours = getattr(reducer, "_knn_indices", None)
    if neighbours is None:
        from sklearn.neighbors import NearestNeighbors
        near = NearestNeighbors(n_neighbors=16, n_jobs=-1).fit(inner)
        neighbours = near.kneighbors(inner, return_distance=False)
    neighbours = np.asarray(neighbours)[:, 1:]

    target, batch = obs[line.target][keep], obs[line.batch][keep]
    control = target == line.control
    umi = (obs[line.umi][keep].astype(float) if line.umi and not parquet
           else (obs["total_counts"][keep].astype(float) if parquet else totals[keep]))
    weight = inner.var(axis=0)
    weight = weight / weight.sum()
    out = {
        "umap": picture.astype(np.float32),
        "core": np.ones(len(keep), dtype=bool),
        "phase": phase[keep],
        "umi": umi.astype(np.float32),
        "strong": np.array(strong),
        "seeded": np.array(seeded),
        "n_cells": np.array(len(keep)),
        "basis_cells": np.array(len(rows)),
        "cycle_genes": np.array([len(g) for g in basis["cycle"]]),
        "pca_share_of_hvg": np.array(basis["share"]),
        "share_batch": np.array(categorical_share(inner, batch) @ weight),
        "share_umi": np.array(linear_share(inner, np.log10(np.maximum(umi, 1))) @ weight),
        "share_cycle": np.array(linear_share(inner, cycle[keep]) @ weight),
        "share_perturbed": np.array(categorical_share(inner, control) @ weight),
        "mixing_batch": neighbour_enrichment(neighbours, batch).astype(np.float32),
    }
    for name, values in (("target", target), ("batch", batch)):
        names, code = np.unique(values, return_inverse=True)
        out[f"{name}_names"], out[f"{name}_codes"] = names.astype(str), code.astype(np.int32)
    if line.channel:
        channel = obs[line.channel][keep]
        names, code = np.unique(channel, return_inverse=True)
        out["channel_names"], out["channel_codes"] = names.astype(str), code.astype(np.int32)
        out["share_channel"] = np.array(categorical_share(inner, channel) @ weight)
        out["mixing_channel"] = neighbour_enrichment(neighbours, channel).astype(np.float32)
    np.savez_compressed(args.out / f"{line.key}_umap.npz", **out)
    say(f"{line.label}: wrote {len(keep):,} embedded cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
