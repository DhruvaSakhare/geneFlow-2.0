#!/usr/bin/env python
"""Reduce one cell line to the few megabytes its figures need. Runs on the cluster, CPU only.

Two products per line, both small enough to copy anywhere:

* ``<line>_summary.npz`` -- from EVERY cell: cells and batches per perturbation, and the
  distributions of counts and detected genes per cell.
* ``<line>_umap.npz`` -- from a SAMPLE: random perturbed cells, random controls, and extra cells
  of the three strongest perturbations. The extra cells are drawn on the UMAP and left out of every
  statistic, since they were chosen for having large effects.

No batch correction anywhere: the project does not use one, and a corrected embedding would hide
the thing the batch panels are there to show.

    python scripts/figures/describe_line.py k562ess --raw RAW --effects EFFECTS --out OUT
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

from scripts.build_effects import _categorical, _cell_ids
from scripts.figures.lines import LINES, Line

# Tirosh et al. 2016, with current symbols beside the retired ones. Whichever exists is used.
S_GENES = """MCM5 PCNA TYMS FEN1 MCM2 MCM4 RRM1 UNG GINS2 MCM6 CDCA7 DTL PRIM1 UHRF1 MLF1IP CENPU
HELLS RFC2 RPA2 NASP RAD51AP1 GMNN WDR76 SLBP CCNE2 UBR7 POLD3 MSH2 ATAD2 RAD51 RRM2 CDC45 CDC6
EXO1 TIPIN DSCC1 BLM CASP8AP2 USP1 CLSPN POLA1 CHAF1B BRIP1 E2F8""".split()
G2M_GENES = """HMGB2 CDK1 NUSAP1 UBE2C BIRC5 TPX2 TOP2A NDC80 CKS2 NUF2 CKS1B MKI67 TMPO CENPF
TACC3 FAM64A PIMREG SMC4 CCNB2 CKAP2L CKAP2 AURKB BUB1 KIF11 ANP32E TUBB4B GTSE1 KIF20B HJURP
CDCA3 HN1 JPT1 CDC20 TTK CDC25C KIF2C RANGAP1 NCAPD2 DLGAP5 CDCA2 CDCA8 ECT2 KIF23 HMMR AURKA
PSRC1 ANLN LBR CKAP5 CENPE CTCF NEK2 G2E3 GAS2L3 CBX5 CENPA""".split()

QUANTILES = np.linspace(0, 1, 1001)


def strongest_targets(effects_path: Path, n: int, min_cells: int = 100) -> list[str]:
    """The ``n`` targets with the largest REPRODUCIBLE effect.

    Ranked on the dot product of the two halves, not on the effect's norm: a norm grows as cells
    get scarcer, so ranking on it picks the noisiest perturbations rather than the strongest.
    """
    with np.load(effects_path) as z:
        shared = np.einsum("ij,ij->i", z["effects_half0"].astype(float), z["effects_half1"])
        shared[(z["n_cells"] < min_cells) | ~np.isfinite(shared)] = -np.inf
        return [str(t) for t in z["targets"][np.argsort(-shared)[:n]]]


def choose_rows(targets, control: str, strong: list[str], n_perturbed, n_control, n_strong, rng):
    """Row numbers to embed, and which of them are the random core rather than extras."""
    is_control = targets == control
    if not is_control.any():
        raise SystemExit(f"no cell is labelled {control!r}; labels look like {targets[:5]}")
    pick = np.zeros(len(targets), dtype=bool)
    for pool, size in ((np.flatnonzero(~is_control), n_perturbed),
                       (np.flatnonzero(is_control), n_control)):
        pick[rng.choice(pool, min(size, len(pool)), replace=False)] = True
    core = pick.copy()
    for gene in strong:
        pool = np.flatnonzero(targets == gene)
        have = int(pick[pool].sum())
        rest = pool[~pick[pool]]
        pick[rng.choice(rest, min(max(n_strong - have, 0), len(rest)), replace=False)] = True
    rows = np.flatnonzero(pick)
    return rows, core[rows]


# ---------------------------------------------------------------- readers
# Each returns (sampled csr matrix, counts per cell on the file's axis, genes detected per cell).


def read_dense(X, rows, block=20000):
    kept, totals, detected = [], [], []
    for start in range(0, X.shape[0], block):
        values = np.asarray(X[start : start + block])
        totals.append(values.sum(axis=1, dtype=np.float64))
        detected.append((values > 0).sum(axis=1))
        here = rows[(rows >= start) & (rows < start + block)] - start
        kept.append(sp.csr_matrix(values[here]))
        print(f"  {start + len(values):,} of {X.shape[0]:,} cells", flush=True)
    return sp.vstack(kept, format="csr"), np.concatenate(totals), np.concatenate(detected)


def read_csr(X, rows, block=20000):
    indptr = X["indptr"][:].astype(np.int64)
    n, width = len(indptr) - 1, int(X.attrs["shape"][1])
    kept, totals = [], []
    for start in range(0, n, block):
        stop = min(start + block, n)
        lo, hi = indptr[start], indptr[stop]
        part = sp.csr_matrix(
            (X["data"][lo:hi], X["indices"][lo:hi], indptr[start : stop + 1] - lo),
            shape=(stop - start, width),
        )
        totals.append(np.asarray(part.sum(axis=1, dtype=np.float64)).ravel())
        kept.append(part[rows[(rows >= start) & (rows < stop)] - start])
    return sp.vstack(kept, format="csr"), np.concatenate(totals), np.diff(indptr)


def read_csc(X, rows, chunk=150_000_000):
    """Sampled rows out of a column-compressed matrix: every value is read, few are kept."""
    indptr = X["indptr"][:].astype(np.int64)
    n, width = (int(v) for v in X.attrs["shape"])
    position = np.full(n, -1, dtype=np.int32)
    position[rows] = np.arange(len(rows))
    totals, detected = np.zeros(n), np.zeros(n, dtype=np.int64)
    out_rows, out_cols, out_values = [], [], []
    for lo in range(0, int(indptr[-1]), chunk):
        hi = min(lo + chunk, int(indptr[-1]))
        cell, values = X["indices"][lo:hi], X["data"][lo:hi]
        totals += np.bincount(cell, weights=values, minlength=n)
        detected += np.bincount(cell, minlength=n)
        keep = np.flatnonzero(position[cell] >= 0)
        out_rows.append(position[cell[keep]])
        out_cols.append(np.searchsorted(indptr, keep + lo, side="right") - 1)
        out_values.append(values[keep])
        print(f"  {hi:,} of {indptr[-1]:,} values", flush=True)
    matrix = sp.csr_matrix(
        (np.concatenate(out_values), (np.concatenate(out_rows), np.concatenate(out_cols))),
        shape=(len(rows), width),
    )
    return matrix, totals, detected


def read_h5ad(line: Line, paths: list[Path], sampler):
    handles = [h5py.File(p, "r") for p in paths]
    symbols = _categorical(handles[0]["var"], line.symbols)
    first = np.concatenate([_cell_ids(h) for h in handles]) if len(handles) > 1 else None
    obs = {}
    for name in {line.target, line.batch, line.channel} - {None}:
        obs[name] = np.concatenate([_categorical(h["obs"], name) for h in handles])
    n = len(obs[line.target])
    unique = np.ones(n, dtype=bool)
    if first is not None:
        # The three H1 files each carry the same 38,176 controls: keep one copy of every cell.
        unique[:] = False
        unique[np.unique(first, return_index=True)[1]] = True
        print(f"{n - unique.sum():,} repeated cells dropped", flush=True)
    distinct = np.flatnonzero(unique)
    picked, core = sampler(obs[line.target][distinct])
    rows = distinct[picked]

    matrices, totals, detected, offset = [], [], [], 0
    for h in handles:
        X = h["X"]
        size = X.shape[0] if isinstance(X, h5py.Dataset) else int(X.attrs["shape"][0])
        here = rows[(rows >= offset) & (rows < offset + size)] - offset
        if isinstance(X, h5py.Dataset):
            part = read_dense(X, here)
        else:
            reader = {"csr_matrix": read_csr, "csc_matrix": read_csc}[X.attrs["encoding-type"]]
            part = reader(X, here)
        for store, value in zip((matrices, totals, detected), part, strict=True):
            store.append(value)
        offset += size
    on_axis = np.concatenate(totals)
    umi = (np.concatenate([h["obs"][line.umi][:] for h in handles]).astype(float)
           if line.umi else on_axis)
    return (sp.vstack(matrices, format="csr"), symbols, rows, core, unique,
            {k: v for k, v in obs.items()}, umi, on_axis, np.concatenate(detected))


def read_parquet(line: Line, paths: list[Path], sampler, metadata: Path):
    import pyarrow.parquet as pq

    genes = pq.read_table(metadata).to_pandas()
    width = int(genes["gene_token_id"].max()) + 1
    symbols = np.full(width, "", dtype=object)
    symbols[genes["gene_token_id"]] = genes["gene_name"].astype(str)

    columns = [line.target, line.batch, "total_counts", "n_genes_by_counts"]
    frames = [pq.read_table(p, columns=columns).to_pandas() for p in paths]
    obs = {c: np.concatenate([f[c].to_numpy() for f in frames]) for c in columns}
    obs = {k: v.astype(str) if v.dtype == object else v for k, v in obs.items()}
    rows, core = sampler(obs[line.target])
    matrices, offset = [], 0
    for path, frame in zip(paths, frames, strict=True):
        here = rows[(rows >= offset) & (rows < offset + len(frame))] - offset
        offset += len(frame)
        table = pq.read_table(path, columns=["gene_token_id", "gene_expression"]).take(here)
        token = table.column("gene_token_id").combine_chunks()
        value = table.column("gene_expression").combine_chunks()
        lengths = np.asarray(token.value_lengths())
        matrices.append(sp.csr_matrix(
            (np.asarray(value.flatten(), dtype=np.float32), np.asarray(token.flatten()),
             np.r_[0, np.cumsum(lengths)]), shape=(len(here), width)))
        print(f"  {path.name}: {len(here)} cells", flush=True)
    umi = obs["total_counts"].astype(float)
    matrix = sp.vstack(matrices, format="csr")
    gap = np.abs(np.asarray(matrix.sum(axis=1)).ravel() - umi[rows]) / umi[rows]
    if np.median(gap) > 0.01:
        raise SystemExit("sampled cells do not sum to their total_counts; rows are misaligned")
    return (matrix, symbols.astype(str), rows, core, np.ones(len(umi), dtype=bool), obs, umi, umi,
            obs["n_genes_by_counts"])


# ---------------------------------------------------------------- summaries


def per_target(targets, groups) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Target names, cells of each, and how many distinct groups those cells sit in."""
    names, code = np.unique(targets, return_inverse=True)
    group_names, group = np.unique(groups, return_inverse=True)
    pairs = np.unique(code.astype(np.int64) * len(group_names) + group)
    n_groups = np.bincount(pairs // len(group_names), minlength=len(names))
    return names, np.bincount(code), n_groups


def categorical_share(scores, labels) -> np.ndarray:
    """Share of each column's variance between groups, corrected for the number of groups.

    Uncorrected, 267 batches would 'explain' about 1% of pure noise in 25,000 cells.
    """
    _, code = np.unique(labels, return_inverse=True)
    n, k = len(code), code.max() + 1
    sizes = np.bincount(code)
    centred = scores - scores.mean(axis=0)
    total = (centred**2).sum(axis=0)
    between = sum(
        sizes[g] * centred[code == g].mean(axis=0) ** 2 for g in range(k)
    )
    return np.clip(1 - (total - between) / (n - k) / (total / (n - 1)), 0, 1)


def linear_share(scores, covariates) -> np.ndarray:
    design = np.column_stack([np.ones(len(scores)), covariates])
    fitted = design @ np.linalg.lstsq(design, scores, rcond=None)[0]
    return 1 - ((scores - fitted) ** 2).sum(axis=0) / (
        (scores - scores.mean(axis=0)) ** 2).sum(axis=0)


def neighbour_enrichment(neighbours, labels) -> np.ndarray:
    """How often a cell's neighbours share its label, over how often a random cell would."""
    _, code = np.unique(labels, return_inverse=True)
    expected = (np.bincount(code)[code] - 1) / (len(code) - 1)
    same = (code[neighbours] == code[:, None]).mean(axis=1)
    return np.where(expected > 0, same / np.maximum(expected, 1e-12), np.nan)


def embed(matrix, symbols, core, batch, control, umi, channel, seed: int) -> dict:
    import anndata as ad
    import scanpy as sc
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors
    from umap import UMAP

    keep = np.asarray((matrix > 0).sum(axis=0)).ravel() >= 10
    keep &= symbols != ""
    adata = ad.AnnData(matrix[:, keep].astype(np.float32))
    adata.var_names = symbols[keep]
    adata.var_names_make_unique()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    phases = [[g for g in genes if g in adata.var_names] for genes in (S_GENES, G2M_GENES)]
    sc.tl.score_genes_cell_cycle(adata, s_genes=phases[0], g2m_genes=phases[1], random_state=seed)

    # Genes and components are chosen on the random core; the extra cells are only projected.
    chosen = sc.pp.highly_variable_genes(adata[core], n_top_genes=2000, inplace=False)
    values = adata.X[:, chosen["highly_variable"].to_numpy()].toarray()
    centre = values[core].mean(axis=0)
    pca = PCA(50, random_state=seed).fit(values[core] - centre)
    pcs = pca.transform(values - centre).astype(np.float32)

    # umap-learn directly: scanpy's neighbours step fails against the cluster's scipy.
    picture = UMAP(n_neighbors=15, min_dist=0.3, random_state=seed).fit_transform(pcs)

    inner = pcs[core]
    near = NearestNeighbors(n_neighbors=31, n_jobs=-1).fit(inner)
    neighbours = near.kneighbors(inner, return_distance=False)[:, 1:]
    weight = inner.var(axis=0)
    weight = weight / weight.sum()
    cycle = adata.obs[["S_score", "G2M_score"]].to_numpy()
    out = {
        "umap": picture.astype(np.float32),
        "phase": adata.obs["phase"].to_numpy().astype(str),
        "cycle_genes": np.array([len(p) for p in phases]),
        "pca_share_of_hvg": np.array(pca.explained_variance_ratio_.sum()),
        "share_batch": np.array(categorical_share(inner, batch[core]) @ weight),
        "share_umi": np.array(linear_share(inner, np.log10(umi[core])) @ weight),
        "share_cycle": np.array(linear_share(inner, cycle[core]) @ weight),
        "share_perturbed": np.array(categorical_share(inner, control[core]) @ weight),
        "mixing_batch": neighbour_enrichment(neighbours, batch[core]).astype(np.float32),
    }
    if channel is not None:
        out["share_channel"] = np.array(categorical_share(inner, channel[core]) @ weight)
        out["mixing_channel"] = neighbour_enrichment(neighbours, channel[core]).astype(np.float32)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("line", choices=sorted(LINES))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--effects", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--perturbed", type=int, default=20000)
    parser.add_argument("--controls", type=int, default=5000)
    parser.add_argument("--strong", type=int, default=150, help="cells of each strongest target")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    line = LINES[args.line]
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    paths = [p for pattern in line.cells for p in sorted(args.raw.glob(pattern))]
    if not paths:
        raise SystemExit(f"no files match {line.cells} under {args.raw}")
    strong = strongest_targets(args.effects / line.effects, 3)
    print(f"{line.label}: {len(paths)} file(s), strongest {strong}", flush=True)

    def sampler(targets):
        return choose_rows(targets, line.control, strong, args.perturbed, args.controls,
                           args.strong, rng)

    if paths[0].suffix == ".parquet":
        metadata = args.raw / "xatlas_orion/metadata/gene_metadata.parquet"
        loaded = read_parquet(line, paths, sampler, metadata)
    else:
        loaded = read_h5ad(line, paths, sampler)
    matrix, symbols, rows, core, unique, obs, umi, on_axis, detected = loaded

    targets, batch = obs[line.target], obs[line.batch]
    names, cells, batches = per_target(targets[unique], batch[unique])
    summary = {
        "targets": names, "cells": cells, "batches": batches,
        "is_control": names == line.control,
        "n_batches_total": np.array(len(np.unique(batch))),
        "umi_q": np.quantile(umi[unique], QUANTILES),
        "umi_axis_q": np.quantile(on_axis[unique], QUANTILES),
        "detected_q": np.quantile(detected[unique], QUANTILES),
        "genes": np.unique(symbols[symbols != ""]),
        "n_axis": np.array(int((symbols != "").sum())),
    }
    if line.channel:
        summary["channels"] = per_target(targets, obs[line.channel])[2]
        summary["n_channels_total"] = np.array(len(np.unique(obs[line.channel])))
    np.savez_compressed(args.out / f"{line.key}_summary.npz", **summary)

    # Kept because reading the sample back out of the raw files is the slow part.
    sp.save_npz(args.out / f"{line.key}_sample.npz", matrix)
    channel = obs[line.channel][rows] if line.channel else None
    picture = embed(matrix, symbols, core, batch[rows], targets[rows] == line.control, umi[rows],
                    channel, args.seed)
    picture.update(core=core, target=targets[rows], batch=batch[rows], umi=umi[rows],
                   strong=np.array(strong))
    if channel is not None:
        picture["channel"] = channel
    np.savez_compressed(args.out / f"{line.key}_umap.npz", **picture)
    print(f"{line.label}: {unique.sum():,} cells summarised, {len(rows):,} embedded", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
