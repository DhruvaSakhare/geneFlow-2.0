"""Turning files on disk into the populations every model in this project is handed.

:class:`~geneflow.models.predictor.PopulationData` is the target: a control matrix per cell line
and a perturbed matrix per ``(cell line, target gene)``. Everything in this module exists to get
from eleven files that disagree with each other to that one structure, without any
``if name == "k562"`` branches — what a dataset's perturbation column is called, what its control
label is, how its ``var`` is indexed and how it is normalised all come from its
:class:`~geneflow.data.registry.DatasetSpec`.

Three things shape the design, and all three come from the survey in ``docs/hpc.md``:

* **Nothing is assumed to fit in memory.** KOLF2.1J is 2.66M cells over 37,567 genes in 189 GB,
  and K562 genome-wide is 1.99M cells. So ``obs`` is read first and on its own — it is small —
  the cells to keep are chosen from it, and only then are those rows of ``X`` read, in chunks.
  Deciding from ``obs`` is the whole trick: a cap of 200 cells per perturbation turns a 189 GB
  read into a few GB without ever materialising the atlas.
* **Files overlap.** The three VCC 2025 H1 files share the same 38,176 control cells, so a
  context is a *set* of files read against one shared barcode ledger and a concatenation of the
  three triples the controls. :class:`GroupBudget` is that ledger.
* **Two backends, one assembly.** h5ad here, X-Atlas parquet in :mod:`geneflow.data.xatlas`.
  Both are read as an iterator of ``(obs chunk, expression chunk)`` and both go through
  :func:`assemble_population`, so neither backend owns a copy of the grouping, dedup, capping or
  normalisation logic.

The expression on disk is raw counts in every one of these files, so normalisation is applied
here rather than assumed to have happened.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from geneflow.data.datasets import PerturbSeqDataset, collate_perturbations
from geneflow.data.harmonise import (
    GeneSpacePolicy,
    build_gene_space,
    deduplicate_features,
    resolve_feature_names,
)
from geneflow.data.multi import merge_populations
from geneflow.data.preprocessing import (
    align_genes,
    normalise_counts,
    select_genes,
    zscore_against_ntc,
)
from geneflow.data.registry import DatasetSpec, ReadSpec, specs_from_config
from geneflow.data.splits import PerturbationSplitSpec, SplitSpec
from geneflow.encoders import build_encoder
from geneflow.encoders.base import CellEncoder
from geneflow.models.predictor import ExperimentKey, PopulationData
from geneflow.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData

    from geneflow.utils.config import Config

logger = get_logger(__name__)

#: One chunk as both backends yield it: the ``obs`` rows and the matching expression rows.
#: ``X`` is dense ``(n_cells, n_genes)`` — chunks are small by construction, and densifying here
#: keeps every consumer from having to care whether the file was csr, csc or dense.
Chunk = tuple[pd.DataFrame, np.ndarray]

#: Group key for the control cells of a context. Not an
#: :class:`~geneflow.models.predictor.ExperimentKey`, because the controls are one population per
#: cell line rather than one per perturbation.
CONTROL_GROUP = "__control__"


# --------------------------------------------------------------------------- h5ad primitives
#
# Read with h5py rather than anndata because two of the files need it: HepG2 and Jurkat store
# their categoricals in the old codes-plus-``__categories`` layout, and because reading three
# obs columns out of a 189 GB file should not involve opening the matrix at all.


def _decode(values: np.ndarray) -> np.ndarray:
    """HDF5 strings come back as bytes; everything downstream compares against ``str``."""
    if values.dtype.kind in {"S", "O"}:
        return np.array(
            [v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v) for v in values],
            dtype=object,
        )
    return values


def _categories_of(handle: h5py.File, dataset: h5py.Dataset, name: str) -> np.ndarray | None:
    """The category labels for a legacy categorical column, or ``None`` if it is not one.

    The old AnnData layout stores a categorical as an integer ``codes`` dataset whose
    ``categories`` attribute points at ``<group>/__categories/<column>``. Depending on the
    writing version that attribute is an HDF5 object reference or a plain path string, so both
    are followed.
    """
    reference = dataset.attrs.get("categories")
    if reference is not None:
        if isinstance(reference, bytes | str):
            key = reference.decode() if isinstance(reference, bytes) else reference
            target = handle.get(key)
        else:  # an HDF5 object reference, which indexes the file directly
            target = handle[reference]
        if target is not None:
            return _decode(target[:])
    parent = dataset.parent
    legacy = parent.get("__categories")
    if isinstance(legacy, h5py.Group) and name in legacy:
        return _decode(legacy[name][:])
    return None


def _column_values(handle: h5py.File, group: h5py.Group, name: str) -> np.ndarray:
    """One ``obs``/``var`` column, whichever of the three layouts it is stored in."""
    node = group[name]
    if isinstance(node, h5py.Group):  # modern categorical: categories + codes side by side
        categories = _decode(node["categories"][:])
        codes = node["codes"][:]
        return _take_codes(categories, codes)
    values = node[:]
    categories = _categories_of(handle, node, name)
    if categories is not None:
        return _take_codes(categories, values)
    return _decode(values)


def _take_codes(categories: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Expand categorical codes, mapping the -1 that means "missing" to an empty string."""
    padded = np.append(categories, "")
    index = np.where(np.asarray(codes) < 0, len(categories), codes)
    return padded[index]


def read_h5ad_obs(
    path: str | Path,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Read ``obs`` — and only ``obs`` — from an ``.h5ad``.

    This is the cheap half of the file and the half that decides everything: which cells are
    controls, which perturbation each cell carries, which batch it was processed in, and what its
    barcode is. Reading it without touching ``X`` is what lets a 189 GB atlas be planned over in
    seconds.

    Args:
        path: The ``.h5ad``.
        columns: Columns to read. ``None`` reads all of them, which for a 2.66M-cell file with a
            dozen columns is still cheap but is rarely what is wanted.

    Returns:
        A frame indexed by cell barcode, with one column per requested ``obs`` column. Missing
        columns are reported together rather than one failed read at a time.
    """
    path = Path(path)
    with h5py.File(path, "r") as handle:
        if "obs" not in handle:
            raise ValueError(f"{path} has no obs group; is it an .h5ad?")
        obs = handle["obs"]
        if isinstance(obs, h5py.Dataset):  # the oldest layout: obs as one compound dataset
            frame = pd.DataFrame(obs[:])
            for column in frame.columns:
                if frame[column].dtype.kind in {"S", "O"}:
                    frame[column] = _decode(frame[column].to_numpy())
            index_name = _index_name(obs)
            if index_name and index_name in frame:
                frame = frame.set_index(index_name)
            return frame if columns is None else frame[_present(frame.columns, columns, path)]

        index_name = _index_name(obs) or "_index"
        available = [key for key in obs.keys() if key not in {"__categories", index_name}]
        wanted = list(available if columns is None else _present(available, columns, path))
        data = {name: _column_values(handle, obs, name) for name in wanted}
        index = _decode(obs[index_name][:]) if index_name in obs else np.arange(_obs_length(obs))
        return pd.DataFrame(data, index=pd.Index(index, name="cell_barcode"))


def _index_name(node: h5py.Group | h5py.Dataset) -> str | None:
    raw = node.attrs.get("_index")
    if raw is None:
        return None
    return raw.decode() if isinstance(raw, bytes) else str(raw)


def _obs_length(obs: h5py.Group) -> int:
    for key in obs:
        node = obs[key]
        if isinstance(node, h5py.Dataset):
            return int(node.shape[0])
        if isinstance(node, h5py.Group) and "codes" in node:
            return int(node["codes"].shape[0])
    return 0


def _present(available: Iterable[str], wanted: Sequence[str], path: Path) -> list[str]:
    have = set(available)
    missing = [name for name in wanted if name not in have]
    if missing:
        raise KeyError(
            f"{path} has no obs column(s) {missing}; it has {sorted(have)}. Check the dataset's "
            "obs_keys against the file rather than against another dataset's convention."
        )
    return list(dict.fromkeys(wanted))


def read_h5ad_var(path: str | Path) -> tuple[list[str], dict[str, np.ndarray]]:
    """Read ``var_names`` and the other ``var`` columns.

    Returns:
        ``(var_names, columns)``. The second is where the *other* naming lives — ``ensembl_id``
        for the Replogle lines, ``gene_name`` for the GSE264667 ones.
    """
    path = Path(path)
    with h5py.File(path, "r") as handle:
        if "var" not in handle:
            raise ValueError(f"{path} has no var group; is it an .h5ad?")
        var = handle["var"]
        if isinstance(var, h5py.Dataset):
            frame = pd.DataFrame(var[:])
            index_name = _index_name(var) or frame.columns[0]
            names = [str(v) for v in _decode(frame[index_name].to_numpy())]
            columns = {
                str(c): _decode(frame[c].to_numpy()) for c in frame.columns if c != index_name
            }
            return names, columns
        index_name = _index_name(var) or "_index"
        names = [str(value) for value in _decode(var[index_name][:])]
        columns = {
            key: _column_values(handle, var, key)
            for key in var
            if key not in {"__categories", index_name}
        }
        return names, columns


def feature_axis(path: str | Path, spec: DatasetSpec) -> tuple[list[str], np.ndarray]:
    """One file's feature names in the spec's feature space, and the columns to keep.

    Resolving Ensembl IDs to symbols can produce repeats, and a repeated name makes the shared
    gene space ambiguous, so the duplicates are dropped here and the mask says which columns
    survived. Doing it at the file's edge means every matrix that leaves this module already
    matches its own ``feature_names``, which is what makes
    :meth:`PopulationData.__post_init__`'s width check a real check rather than a tautology.

    Returns:
        ``(feature_names, keep_mask)`` with ``keep_mask`` over the file's original columns.
    """
    if spec.format == "xatlas_parquet":
        # X-Atlas/Orion carries no var at all: a row is (gene_token_id, gene_expression) lists and
        # the token -> gene table is a separate file. Without this branch the glob in `paths` was
        # handed to h5py, which failed with "unable to open file ... HCT116_*.parquet" — the two
        # parquet lines could not even report their gene list, let alone join a shared axis.
        from geneflow.data.xatlas import load_gene_metadata

        if spec.gene_metadata_path is None:
            raise ValueError(
                f"dataset {spec.name} is xatlas_parquet but names no gene_metadata_path; the "
                "token ids mean nothing without metadata/gene_metadata.parquet"
            )
        names, keep = deduplicate_features(load_gene_metadata(spec.gene_metadata_path))
        return names, keep

    index, columns = read_h5ad_var(path)
    resolved = resolve_feature_names(index, columns, spec.var_keys)
    names, keep = deduplicate_features(resolved)
    dropped = int((~keep).sum())
    if dropped:
        logger.info(
            "%s: dropped %d of %d var columns whose %s name repeats an earlier column",
            Path(path).name,
            dropped,
            len(resolved),
            spec.var_keys.feature_space,
        )
    return names, keep


# --------------------------------------------------------------------------- reading X


def _matrix_shape(node: h5py.Group | h5py.Dataset) -> tuple[int, int]:
    if isinstance(node, h5py.Dataset):
        return int(node.shape[0]), int(node.shape[1])
    shape = node.attrs.get("shape")
    if shape is None:
        raise ValueError("sparse X has no shape attribute; the file is not a readable .h5ad")
    return int(shape[0]), int(shape[1])


def _encoding(node: h5py.Group | h5py.Dataset) -> str:
    if isinstance(node, h5py.Dataset):
        return "dense"
    raw = node.attrs.get("encoding-type") or node.attrs.get("h5sparse_format") or ""
    text = raw.decode() if isinstance(raw, bytes) else str(raw)
    if "csc" in text:
        return "csc"
    if "csr" in text:
        return "csr"
    # No encoding attribute: infer from indptr, which has one entry per row for csr and per
    # column for csc. Guessing wrong here would transpose the matrix, so it is checked.
    raise ValueError(
        "sparse X carries no encoding-type attribute, so csr and csc cannot be told apart; "
        "re-write the file with a current anndata before loading it"
    )


def _read_csr_rows(node: h5py.Group, rows: np.ndarray, n_genes: int) -> np.ndarray:
    """Dense block of the given rows from a row-compressed matrix.

    Row-compressed is the easy case: a row is contiguous on disk. The spanning block from the
    first wanted row to the last is read in one go when it is not much larger than the rows
    themselves, and row by row when the wanted rows are scattered and the span would be most of
    the file.
    """
    indptr = node["indptr"]
    bounds = indptr[:]
    starts = bounds[rows]
    stops = bounds[rows + 1]
    needed = int((stops - starts).sum())
    out = np.zeros((len(rows), n_genes), dtype=np.float32)
    if needed == 0:
        return out

    span_start, span_stop = int(starts.min()), int(stops.max())
    if (span_stop - span_start) <= max(4 * needed, 1_000_000):
        data = node["data"][span_start:span_stop]
        indices = node["indices"][span_start:span_stop]
        for i, (start, stop) in enumerate(zip(starts, stops, strict=True)):
            lo, hi = int(start) - span_start, int(stop) - span_start
            out[i, indices[lo:hi]] = data[lo:hi]
        return out

    data_set, index_set = node["data"], node["indices"]
    for i, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        if stop > start:
            out[i, index_set[int(start) : int(stop)]] = data_set[int(start) : int(stop)]
    return out


def _read_csc_rows(
    node: h5py.Group,
    rows: np.ndarray,
    n_cells: int,
    n_genes: int,
    gene_block: int = 2_000,
) -> np.ndarray:
    """Dense block of the given rows from a column-compressed matrix.

    KOLF2.1J is csc, which is why ``docs/hpc.md`` warns that reading it by cell is slow: a cell's
    values are scattered across 37,567 separate column segments, so there is no way to read one
    cell without touching every column. What *is* avoidable is doing that more than once, so the
    columns are swept a block at a time and every wanted row is filled on the same pass.

    The cost of that choice is memory: the whole selected block is materialised, so the caller's
    per-group cap, not this function, is what keeps the footprint sane. 200 cells per
    perturbation over 1,332 perturbations of KOLF2.1J is ~40 GB dense — chunking the *output*
    does not help, and the cap is the knob that does.
    """
    indptr = node["indptr"][:]
    data_set, index_set = node["data"], node["indices"]
    out = np.zeros((len(rows), n_genes), dtype=np.float32)

    # Where each of the file's cells lands in the output, -1 for the ones not wanted. One int64
    # per cell in the file: 21 MB for KOLF2.1J, against 189 GB of matrix.
    position = np.full(n_cells, -1, dtype=np.int64)
    position[rows] = np.arange(len(rows))

    for start_gene in range(0, n_genes, gene_block):
        stop_gene = min(start_gene + gene_block, n_genes)
        lo, hi = int(indptr[start_gene]), int(indptr[stop_gene])
        if hi <= lo:
            continue
        indices = index_set[lo:hi]
        data = data_set[lo:hi]
        # Which gene each entry belongs to, recovered from the block's own indptr.
        counts = np.diff(indptr[start_gene : stop_gene + 1])
        gene_of_entry = np.repeat(np.arange(start_gene, stop_gene), counts)
        destination = position[indices]
        wanted = destination >= 0
        if not wanted.any():
            continue
        out[destination[wanted], gene_of_entry[wanted]] = data[wanted]
    return out


def read_h5ad_rows(path: str | Path, rows: np.ndarray) -> np.ndarray:
    """Dense ``(len(rows), n_genes)`` block of ``X``, whatever layout it is stored in.

    ``rows`` must be sorted and unique: HDF5 fancy indexing requires it for dense matrices, and
    for the sparse layouts it is what keeps the read sequential.
    """
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size and (np.any(np.diff(rows) <= 0)):
        raise ValueError("rows must be sorted and unique")
    with h5py.File(Path(path), "r") as handle:
        if "X" not in handle:
            raise ValueError(f"{path} has no X; is it an .h5ad?")
        node = handle["X"]
        n_cells, n_genes = _matrix_shape(node)
        if rows.size and int(rows.max()) >= n_cells:
            raise IndexError(f"row {int(rows.max())} is past the {n_cells} cells in {path}")
        if rows.size == 0:
            return np.zeros((0, n_genes), dtype=np.float32)
        kind = _encoding(node)
        if kind == "dense":
            return np.asarray(node[rows, :], dtype=np.float32)
        if kind == "csr":
            return _read_csr_rows(node, rows, n_genes)
        return _read_csc_rows(node, rows, n_cells, n_genes)


def iter_h5ad_chunks(
    path: str | Path,
    rows: np.ndarray,
    obs: pd.DataFrame,
    chunk_size: int = 50_000,
    gene_mask: np.ndarray | None = None,
) -> Iterator[Chunk]:
    """Yield ``(obs chunk, expression chunk)`` for the chosen rows of one ``.h5ad``.

    This is the h5ad half of the backend contract that :mod:`geneflow.data.xatlas` fills for the
    X-Atlas parquet files. Both yield the same pair, so :func:`assemble_population` is written
    once.

    Args:
        path: The ``.h5ad``.
        rows: Row positions to read, sorted and unique — normally from :func:`plan_rows`.
        obs: The file's ``obs``, already read. Passed in rather than re-read because the planning
            step has it and the file is large.
        chunk_size: Cells per yielded chunk.
        gene_mask: Columns to keep, from :func:`feature_axis`. Applied here so a dropped
            duplicate never reaches the assembly.
    """
    rows = np.asarray(rows, dtype=np.int64)
    if _layout_of(path) == "csc":
        # A column-compressed file has to be swept column by column whatever the chunking is, so
        # chunking the *read* would sweep it once per chunk — fourteen passes over 189 GB rather
        # than one. The selection is read in a single sweep and chunked afterwards; its size is
        # bounded by the caller's per-group cap, which is why that cap exists.
        selected = read_h5ad_rows(path, rows)
        if gene_mask is not None:
            selected = selected[:, gene_mask]
        for start in range(0, len(rows), chunk_size):
            block = slice(start, start + chunk_size)
            yield obs.iloc[rows[block]], selected[block]
        return

    for start in range(0, len(rows), chunk_size):
        block = rows[start : start + chunk_size]
        expression = read_h5ad_rows(path, block)
        if gene_mask is not None:
            expression = expression[:, gene_mask]
        yield obs.iloc[block], expression


def _layout_of(path: str | Path) -> str:
    """``dense``, ``csr`` or ``csc`` for one file's ``X``, without reading any of it."""
    with h5py.File(Path(path), "r") as handle:
        if "X" not in handle:
            raise ValueError(f"{path} has no X; is it an .h5ad?")
        return _encoding(handle["X"])


# --------------------------------------------------------------------------- planning
#
# Dedup and capping live in one object used by both the h5ad planner (which decides before
# reading X) and the assembly (which enforces it on whatever a backend hands over). The parquet
# reader cannot plan ahead, so the assembly has to be able to do it; the h5ad reader can, and
# that is where the out-of-core win comes from.


class GroupBudget:
    """Which cells a population still wants: the barcode ledger and the per-group cap.

    Two jobs that have to be done together, because both are answered per cell and both have to
    hold across *files*:

    * **Dedup.** The three VCC 2025 H1 files contain the same 38,176 control cells. Concatenating
      them does not give 114,528 controls, it gives one population counted three times, with a
      variance three times too confident and a mean that looks better-estimated than it is. A
      barcode seen once is never admitted again.
    * **Capping.** A population does not need 146,747 cells. The cap is what makes KOLF2.1J
      loadable at all, and keeping it in the same place as the ledger means a capped group and a
      deduplicated group cannot disagree about how full the group is.

    Cells are admitted in the order the file presents them. That is deterministic and lets the
    reader stop early, and it is a sampling bias where a file is ordered by anything that matters
    (batch, plate, 10x lane). ``shuffle_seed`` trades the early stop for a random sample of each
    group instead; it still only reads ``obs``, so the trade is read time, not memory.
    """

    def __init__(
        self,
        max_cells_per_group: int | None = None,
        control_cap: int | None = None,
        control_key: object | None = None,
    ) -> None:
        self.max_cells_per_group = max_cells_per_group
        self.control_cap = control_cap if control_cap is not None else max_cells_per_group
        self.control_key = control_key
        self.seen: set[str] = set()
        self.filled: dict[object, int] = {}

    def cap_for(self, group: object) -> int | None:
        """The cap on one group. Controls get their own, being everyone's denominator."""
        if self.control_key is not None and group == self.control_key:
            return self.control_cap
        return self.max_cells_per_group

    def room_in(self, group: object) -> int | None:
        """How many more cells ``group`` will accept; ``None`` for unlimited."""
        cap = self.cap_for(group)
        if cap is None:
            return None
        return max(cap - self.filled.get(group, 0), 0)

    def admit(
        self,
        barcodes: Sequence[str],
        groups: Sequence[object],
        shuffle_seed: int | None = None,
    ) -> np.ndarray:
        """Which of these cells to keep, as a boolean mask, updating the ledger.

        Args:
            barcodes: Cell barcode per candidate cell.
            groups: Group key per candidate cell — normally an :class:`ExperimentKey` or the
                control key.
            shuffle_seed: Sample each over-full group at random rather than taking the first
                cells in file order.

        Returns:
            A boolean mask over the candidates.
        """
        barcodes = [str(b) for b in barcodes]
        keep = np.zeros(len(barcodes), dtype=bool)
        order = np.arange(len(barcodes))
        if shuffle_seed is not None:
            order = np.random.default_rng(shuffle_seed).permutation(order)

        for i in order:
            barcode = barcodes[i]
            if barcode in self.seen:
                continue
            group = groups[i]
            room = self.room_in(group)
            if room == 0:
                continue
            self.seen.add(barcode)
            self.filled[group] = self.filled.get(group, 0) + 1
            keep[i] = True
        return keep

    def satisfied(self, groups: Iterable[object]) -> bool:
        """True once every named group is full, so there is nothing left to read for.

        Only meaningful when the groups wanted are known in advance — fine-tuning on a named set
        of perturbations, which is exactly the case where skipping the rest of a 189 GB file
        matters most.
        """
        if self.max_cells_per_group is None:
            return False
        return all(self.room_in(group) == 0 for group in groups)


def plan_rows(
    obs: pd.DataFrame,
    spec: DatasetSpec,
    cell_line: str,
    budget: GroupBudget,
    target_genes: Sequence[str] | None = None,
    shuffle_seed: int | None = None,
) -> tuple[np.ndarray, list[object]]:
    """Choose the rows of one file to read, from its ``obs`` alone.

    The out-of-core design in one function: grouping, dedup against earlier files and the
    per-group cap are all decided here, where a row costs a few bytes, so that ``X`` is only
    touched for the cells that will actually end up in a population.

    Args:
        obs: The file's ``obs``, from :func:`read_h5ad_obs`.
        spec: Supplies the perturbation column and the control label.
        cell_line: The context these cells belong to, already namespaced.
        budget: Ledger and caps, carried across the files of one context.
        target_genes: Keep only these perturbations (the controls are always kept — an effect is
            undefined without them). ``None`` keeps every perturbation.
        shuffle_seed: Passed to :meth:`GroupBudget.admit`.

    Returns:
        ``(rows, groups)``: the sorted row positions to read, and the group key of each.
    """
    column = spec.obs_keys.target_gene
    if column not in obs.columns:
        raise KeyError(
            f"obs has no column {column!r} (dataset {spec.name!r} names it as its perturbation "
            f"column); obs has {sorted(obs.columns)}"
        )
    labels = obs[column].astype(str).to_numpy()
    is_control = labels == str(spec.control_label)
    if not is_control.any():
        logger.warning(
            "no cell in this file of %s carries the control label %r; the context's controls "
            "must come from another of its files or the label is wrong for this source",
            spec.name,
            spec.control_label,
        )

    groups: list[object] = [
        CONTROL_GROUP if control else ExperimentKey(cell_line, label)
        for label, control in zip(labels, is_control, strict=True)
    ]
    candidates = np.ones(len(groups), dtype=bool)
    if target_genes is not None:
        wanted = set(target_genes)
        candidates = np.array(
            [control or label in wanted for label, control in zip(labels, is_control, strict=True)]
        )

    positions = np.flatnonzero(candidates)
    keep = budget.admit(
        obs.index.to_numpy()[positions].astype(str),
        [groups[i] for i in positions],
        shuffle_seed=shuffle_seed,
    )
    rows = positions[keep]
    return rows, [groups[i] for i in rows]


# --------------------------------------------------------------------------- assembly


def assemble_population(
    chunks: Iterable[Chunk],
    spec: DatasetSpec,
    cell_line: str,
    feature_names: Sequence[str],
    gene_space: Sequence[str] | None = None,
    budget: GroupBudget | None = None,
    groups: Sequence[object] | None = None,
    barcode_column: str | None = None,
) -> tuple[np.ndarray, dict[ExperimentKey, np.ndarray], dict[str, list[str]]]:
    """Fold an ``(obs, X)`` iterator into one context's control and perturbed matrices.

    The backend-agnostic half: both :func:`iter_h5ad_chunks` and
    :func:`geneflow.data.xatlas.read_xatlas` yield the same pair, so grouping, normalisation and
    the gene-space reindex happen once, here, rather than once per file format.

    Normalisation is applied per chunk, which is exact for the library-size step — a cell's total
    counts are a property of its own row — and is why chunking does not change the result.
    Z-scoring against same-batch controls is the exception and is applied by
    :func:`load_population` once the context is assembled, because it needs that batch's controls,
    which may be in another chunk or another file.

    Args:
        chunks: The ``(obs, expression)`` stream.
        spec: Perturbation column, control label and normalisation.
        cell_line: Namespaced context the cells belong to.
        feature_names: Columns of the incoming expression.
        gene_space: Reindex onto this shared axis, filling genes the dataset never measured.
            ``None`` keeps ``feature_names``.
        budget: Enforces dedup and caps on what the backend hands over. A stream already planned
            by :func:`plan_rows` passes through unchanged; a stream that cannot be planned ahead
            (parquet) is filtered here.
        groups: Pre-computed group keys, aligned with the concatenated chunks. Saves recomputing
            what :func:`plan_rows` already worked out.
        barcode_column: ``obs`` column holding the cell barcode, when the index does not. The
            X-Atlas reader resets its index per chunk, so positional indices there would make
            every chunk's cell 0 look like a duplicate of the last one's — hence this is required
            rather than inferred when deduplicating a stream whose index is positional.

    Returns:
        ``(control, perturbed, batches)`` — the control matrix, the perturbed matrix per
        experiment, and the batch label of every kept cell per group key, which the z-scoring
        step needs.
    """
    column = spec.obs_keys.target_gene
    batch_column = spec.obs_keys.batch
    control_parts: list[np.ndarray] = []
    parts: dict[ExperimentKey, list[np.ndarray]] = {}
    batches: dict[str, list[str]] = {}
    consumed = 0

    for obs_chunk, expression in chunks:
        expression = np.asarray(expression, dtype=np.float32)
        if expression.shape[0] != len(obs_chunk):
            raise ValueError(
                f"chunk has {expression.shape[0]} expression rows but {len(obs_chunk)} obs rows"
            )
        if expression.shape[1] != len(feature_names):
            raise ValueError(
                f"chunk has {expression.shape[1]} columns but {len(feature_names)} feature names"
            )

        if groups is not None:
            keys = list(groups[consumed : consumed + len(obs_chunk)])
        else:
            labels = obs_chunk[column].astype(str).to_numpy()
            keys = [
                CONTROL_GROUP if label == str(spec.control_label) else ExperimentKey(
                    cell_line, label
                )
                for label in labels
            ]
        consumed += len(obs_chunk)

        if budget is not None and groups is None:
            mask = budget.admit(_barcodes(obs_chunk, barcode_column), keys)
            if not mask.any():
                continue
            expression = expression[mask]
            obs_chunk = obs_chunk[mask]
            keys = [key for key, take in zip(keys, mask, strict=True) if take]

        normalised = normalise_counts(
            expression,
            target_sum=spec.normalisation.target_sum,
            log1p=spec.normalisation.log1p,
        )
        if gene_space is not None:
            normalised = align_genes(normalised, feature_names, gene_space)

        batch_labels = (
            obs_chunk[batch_column].astype(str).to_numpy()
            if batch_column and batch_column in obs_chunk.columns
            else np.full(len(obs_chunk), "all", dtype=object)
        )
        for i, key in enumerate(keys):
            row = normalised[i : i + 1]
            if key == CONTROL_GROUP:
                control_parts.append(row)
                batches.setdefault(CONTROL_GROUP, []).append(str(batch_labels[i]))
            else:
                parts.setdefault(key, []).append(row)
                batches.setdefault(str(key), []).append(str(batch_labels[i]))

    width = len(gene_space) if gene_space is not None else len(feature_names)
    control = (
        np.vstack(control_parts).astype(np.float32)
        if control_parts
        else np.zeros((0, width), dtype=np.float32)
    )
    perturbed = {key: np.vstack(rows).astype(np.float32) for key, rows in parts.items()}
    return control, perturbed, batches


def _barcodes(obs_chunk: pd.DataFrame, barcode_column: str | None) -> np.ndarray:
    """The identity to deduplicate on, refusing a positional one.

    Deduplicating on a ``RangeIndex`` would not deduplicate anything — it would conflate cell 0
    of every chunk with cell 0 of every other — so a stream that has no barcodes has to say
    which column carries them instead of being quietly mis-filtered.
    """
    if barcode_column is not None:
        if barcode_column not in obs_chunk.columns:
            raise KeyError(
                f"obs has no barcode column {barcode_column!r}; it has "
                f"{sorted(obs_chunk.columns)}"
            )
        return obs_chunk[barcode_column].astype(str).to_numpy()
    if isinstance(obs_chunk.index, pd.RangeIndex):
        raise ValueError(
            "this stream's obs is indexed by position, so deduplicating on it would collapse "
            "one cell per chunk rather than the repeats. Pass barcode_column=<the obs column "
            "holding the cell barcode>, or drop the budget if the stream has no repeats."
        )
    return obs_chunk.index.to_numpy().astype(str)


# --------------------------------------------------------------------------- the entry point


def load_population(
    spec: DatasetSpec,
    contexts: Sequence[str] | None = None,
    target_genes: Sequence[str] | None = None,
    gene_space: Sequence[str] | None = None,
    read: ReadSpec | None = None,
    shuffle_seed: int | None = None,
) -> PopulationData:
    """Read one dataset off disk as a :class:`PopulationData`.

    This is the function the rest of the project was waiting on: every predictor, every baseline
    and the whole of :mod:`geneflow.evaluation.predictions` takes a ``PopulationData`` and nothing
    else, and until now there was no way to build one from the files on the cluster.

    What it does per context: read ``obs`` from each of the context's files, decide which rows to
    keep (:func:`plan_rows` — grouped by the spec's perturbation column, deduplicated against the
    files already read, capped per group), read only those rows of ``X`` in chunks, normalise and
    fold them into matrices (:func:`assemble_population`), and finally z-score against same-batch
    controls where the spec asks for it.

    Args:
        spec: The dataset. Everything per-dataset — perturbation column, control label, var
            naming, units, caps — comes from here.
        contexts: Contexts to load, bare or namespaced. ``None`` loads all of them.
        target_genes: Load only these perturbations. The controls come regardless. This is the
            cheap path for fine-tuning on a subset: the unwanted cells are never read.
        gene_space: A shared feature axis to reindex onto, from
            :func:`geneflow.data.harmonise.build_gene_space`. ``None`` uses the dataset's own,
            which for a multi-context dataset is the intersection of its files' axes.
        read: Overrides ``spec.read`` for this call, for a one-off smaller sample.
        shuffle_seed: Sample each over-full group at random rather than taking the cells a file
            happens to list first.

    Returns:
        Controls per context and a perturbed population per ``(context, target gene)``, in the
        units ``spec.normalisation.units`` names.

    Raises:
        ValueError: If the dataset is not h5ad (the parquet backend lives in
            :mod:`geneflow.data.xatlas`), or if a context ends up with perturbed cells and no
            controls to measure them against.
    """
    if spec.format != "h5ad":
        raise ValueError(
            f"dataset {spec.name!r} is in {spec.format!r} format; load_population reads h5ad. "
            "The X-Atlas parquet files go through geneflow.data.xatlas."
        )
    read = read or spec.read
    wanted = list(contexts) if contexts is not None else spec.contexts

    control: dict[str, np.ndarray] = {}
    perturbed: dict[ExperimentKey, np.ndarray] = {}
    control_batch: dict[str, np.ndarray] = {}
    perturbed_batch: dict[ExperimentKey, np.ndarray] = {}
    axis: list[str] | None = None

    for context in wanted:
        qualified = _qualified(spec, context)
        files = spec.paths_for(context)
        budget = GroupBudget(
            max_cells_per_group=read.max_cells_per_group,
            control_cap=read.control_cap,
            control_key=CONTROL_GROUP,
        )
        context_control: list[np.ndarray] = []
        context_perturbed: dict[ExperimentKey, list[np.ndarray]] = {}
        context_batches: dict[str, list[str]] = {}
        context_axis: list[str] | None = None

        for path in files:
            if not Path(path).exists():
                raise FileNotFoundError(
                    f"dataset {spec.name!r} context {context!r} expects {path}, which is not "
                    "there; the real files are on the DTU cluster under /work3/s225191/vcc/data"
                )
            names, keep = feature_axis(path, spec)
            if context_axis is None:
                context_axis = names
            elif names != context_axis:
                raise ValueError(
                    f"the files of context {context!r} disagree about their genes "
                    f"({len(context_axis)} vs {len(names)} features); they cannot be read as one "
                    "population without a shared gene_space"
                )
            obs = read_h5ad_obs(path, _obs_columns(spec))
            rows, groups = plan_rows(
                obs,
                spec,
                qualified,
                budget,
                target_genes=target_genes,
                shuffle_seed=shuffle_seed,
            )
            logger.info(
                "%s: keeping %d of %d cells from %s",
                spec.name,
                len(rows),
                len(obs),
                Path(path).name,
            )
            chunks = iter_h5ad_chunks(
                path, rows, obs, chunk_size=read.chunk_size, gene_mask=keep
            )
            one_control, one_perturbed, one_batches = assemble_population(
                chunks,
                spec,
                qualified,
                feature_names=names,
                gene_space=gene_space,
                groups=groups,
            )
            if one_control.shape[0]:
                context_control.append(one_control)
            for key, matrix in one_perturbed.items():
                context_perturbed.setdefault(key, []).append(matrix)
            for key, labels in one_batches.items():
                context_batches.setdefault(key, []).extend(labels)

            if target_genes is not None and budget.satisfied(
                [CONTROL_GROUP, *(ExperimentKey(qualified, gene) for gene in target_genes)]
            ):
                logger.info("%s: every requested population is full, skipping the rest", spec.name)
                break

        resolved_axis = list(gene_space) if gene_space is not None else (context_axis or [])
        if axis is not None and resolved_axis != axis:
            raise ValueError(
                f"context {qualified!r} has a different gene list from the contexts already "
                f"loaded ({len(resolved_axis)} vs {len(axis)} features). Pass gene_space= from "
                "geneflow.data.harmonise.build_gene_space so every context lands on one axis; "
                "a PopulationData whose matrices mean different columns is unscoreable."
            )
        axis = resolved_axis
        width = len(axis)
        merged_control = (
            np.vstack(context_control).astype(np.float32)
            if context_control
            else np.zeros((0, width), dtype=np.float32)
        )
        merged_perturbed = {
            key: np.vstack(rows).astype(np.float32) for key, rows in context_perturbed.items()
        }
        merged_perturbed = {
            key: matrix
            for key, matrix in merged_perturbed.items()
            if matrix.shape[0] >= read.min_cells_per_group
        }

        if merged_perturbed and merged_control.shape[0] == 0:
            raise ValueError(
                f"context {qualified!r} has perturbed cells but no control cells. Its control "
                f"label is configured as {spec.control_label!r}; check that against the file, "
                "since an effect measured against no control is not an effect."
            )

        if spec.normalisation.zscore_against_ntc:
            merged_control, merged_perturbed = _zscore_context(
                merged_control, merged_perturbed, context_batches, spec
            )

        control[qualified] = merged_control
        perturbed.update(merged_perturbed)
        # Carry the batch labels through, so the effect can be computed within batch rather than
        # against a control mean pooled over all of them. They were already being read for the
        # z-scoring path and then dropped; the baselines never saw them, which meant every
        # baseline effect had its batch offsets folded in as biology.
        if context_batches:
            control_labels = context_batches.get(CONTROL_GROUP)
            if control_labels is not None and len(control_labels) == merged_control.shape[0]:
                control_batch[qualified] = np.asarray(control_labels)
            for key, matrix in merged_perturbed.items():
                labels = context_batches.get(str(key))
                # Length is checked per population rather than trusted: a mismatch would silently
                # attribute cells to the wrong batches, which is worse than not matching at all.
                if labels is not None and len(labels) == matrix.shape[0]:
                    perturbed_batch[key] = np.asarray(labels)

    if control_batch or perturbed_batch:
        logger.info(
            "batch labels available for %d control population(s) and %d perturbed population(s); "
            "effects will be computed within batch",
            len(control_batch),
            len(perturbed_batch),
        )

    return PopulationData(
        control=control,
        perturbed=perturbed,
        feature_names=list(axis) if axis else None,
        control_batch=control_batch or None,
        perturbed_batch=perturbed_batch or None,
    )


def load_populations(
    specs: Sequence[DatasetSpec],
    gene_space: Sequence[str] | None = None,
    **kwargs: object,
) -> dict[str, PopulationData]:
    """One :class:`PopulationData` per dataset, keyed by dataset name.

    Kept separate per dataset rather than merged: they are not necessarily in the same units, and
    :func:`geneflow.data.multi.check_units` is what decides whether merging them is a claim the
    run is allowed to make. See :func:`geneflow.data.multi.merge_populations`.
    """
    return {
        spec.name: load_population(spec, gene_space=gene_space, **kwargs)  # type: ignore[arg-type]
        for spec in specs
    }


def dataset_feature_axis(spec: DatasetSpec) -> list[str]:
    """One dataset's resolved gene list, read from ``var`` alone.

    Building a shared gene space needs every dataset's gene list and nothing else, so this reads
    only ``var`` — kilobytes — rather than opening the matrices. Where a dataset's files disagree
    (they should not), the intersection is taken and the shrinkage is logged.
    """
    axes: list[list[str]] = []
    for context in spec.contexts:
        for path in spec.paths_for(context):
            names, _ = feature_axis(path, spec)
            axes.append(names)
    if not axes:
        return []
    shared = set(axes[0]).intersection(*(set(axis) for axis in axes[1:]))
    if len(shared) != len(axes[0]):
        logger.warning(
            "the files of dataset %s do not share one gene list; taking the %d genes common to "
            "all of them, down from %d in the first file",
            spec.name,
            len(shared),
            len(axes[0]),
        )
    return [gene for gene in axes[0] if gene in shared]


def _qualified(spec: DatasetSpec, context: str) -> str:
    bare = context.split(":", 1)[1] if ":" in context else context
    return f"{spec.name}:{bare}"


def _obs_columns(spec: DatasetSpec) -> list[str]:
    """The ``obs`` columns a spec actually needs. Reading more of a 2.66M-cell frame is waste."""
    keys = spec.obs_keys
    wanted = [keys.target_gene, keys.batch, keys.control_flag, keys.cell_line]
    return [name for name in dict.fromkeys(wanted) if name]


def _zscore_context(
    control: np.ndarray,
    perturbed: Mapping[ExperimentKey, np.ndarray],
    batches: Mapping[str, list[str]],
    spec: DatasetSpec,
) -> tuple[np.ndarray, dict[ExperimentKey, np.ndarray]]:
    """Z-score a whole context against its own batches' controls.

    Deferred to here rather than done per chunk because the statistics are a property of a
    batch's control cells, and those are spread over the chunks and, for a multi-file context,
    over the files. Doing it per chunk would z-score each chunk against whichever controls
    happened to land in it.

    The statistics come from the controls that were *kept*, so a tight ``max_control_cells``
    makes them noisier; that is the cap's real cost, and ``min_controls_per_batch`` is the floor
    that refuses to pretend otherwise.
    """
    keys = list(perturbed)
    stacked = np.vstack([control, *(perturbed[key] for key in keys)]) if keys else control
    labels = list(batches.get(CONTROL_GROUP, [])) + [
        label for key in keys for label in batches.get(str(key), [])
    ]
    if len(labels) != stacked.shape[0]:
        raise ValueError(
            f"{len(labels)} batch labels for {stacked.shape[0]} cells; the batch column "
            f"{spec.obs_keys.batch!r} did not survive loading"
        )
    is_control = np.zeros(stacked.shape[0], dtype=bool)
    is_control[: control.shape[0]] = True

    zscored = zscore_against_ntc(
        stacked,
        labels,
        is_control,
        min_controls=spec.normalisation.min_controls_per_batch,
    )
    out: dict[ExperimentKey, np.ndarray] = {}
    cursor = control.shape[0]
    for key in keys:
        size = perturbed[key].shape[0]
        out[key] = zscored[cursor : cursor + size]
        cursor += size
    return zscored[: control.shape[0]], out


# --------------------------------------------------------------------------- AnnData helpers


def load_cell_line(path: str | Path, backed: bool = True) -> AnnData:
    """Load one cell line's Perturb-seq experiment from an ``.h5ad`` file.

    Prefer :func:`load_population` for anything that feeds a model: this hands back an
    :class:`anndata.AnnData` with whatever column names the file happens to use, where
    ``load_population`` hands back the structure the predictors take, with the spec's naming
    already applied.

    Args:
        path: Path to the ``.h5ad``.
        backed: Keep the matrix on disk rather than in memory. The larger lines (K562 at 2,161
            perturbations) do not comfortably fit otherwise.

    Returns:
        The loaded object, with ``obs`` carrying whatever the file carries.
    """
    import anndata

    return anndata.read_h5ad(Path(path), backed="r" if backed else None)


def load_atlas(paths: dict[str, str | Path], backed: bool = True) -> dict[str, AnnData]:
    """Load several cell lines, keyed by line name."""
    return {line: load_cell_line(path, backed=backed) for line, path in paths.items()}


#: Which side of a split each loader serves, and whether it is shuffled. Validation and test are
#: read in a fixed order so that two evaluations of the same checkpoint are the same evaluation.
SPLIT_SIDES = ("train", "val", "test")

#: File extension a fitted latent basis is cached under, per latent space. PCA saves an ``.npz``
#: of components, the VAE a torch checkpoint; the frozen foundation encoders are not fitted here
#: and so have no basis of ours to cache.
_BASIS_SUFFIX = {"pca": ".npz", "vae": ".pt"}

#: Default location of the shared latent basis, when no config names one. Deliberately *not*
#: under a per-dataset ``latents.cache``: the basis is shared across datasets and stages by
#: design, and a per-dataset default is how the two stages end up in two different spaces.
DEFAULT_BASIS_DIR = Path("data/latents/basis")



def _panel_of_cached_basis(cfg: Config) -> list[str] | None:
    """The gene list a cached latent basis was fitted over, or None if there is no basis yet.

    Returns the genes in the basis's own order, which is the order its components are indexed by.
    A basis with no recorded gene list is treated as absent rather than guessed at: pinning to the
    wrong order would read every column as a different gene and raise nothing.
    """
    path = latent_basis_path(cfg)
    if not path.exists():
        return None
    try:
        # The blob is a JSON string, not a pickled dict: read it the way the encoder writes it.
        # Reading it as a dict silently yields None, which turns this whole guard into a no-op.
        meta = json.loads(str(np.load(path, allow_pickle=False)["meta"]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("could not read the cached basis at %s (%s); selecting a panel", path, exc)
        return None
    genes = meta.get("gene_names") if isinstance(meta, dict) else None
    if not genes:
        return None
    return [str(gene) for gene in genes]


def build_dataloaders(
    cfg: Config,
    split: SplitSpec | PerturbationSplitSpec,
    panel: Sequence[str] | None = None,
) -> dict[str, DataLoader]:
    """Build train / val / test dataloaders for one split.

    This is the seam between :func:`load_population` and
    :meth:`geneflow.training.trainer.Trainer.train_step`: files on disk in, batches of latent
    ``(control cell, perturbed cell)`` pairs out. Both split kinds are handled, because the two
    training stages ask different questions of the same code:

    * :class:`~geneflow.data.splits.SplitSpec` — a **cell line** split, for pretraining. Each
      side gets whole contexts; a line in ``test_lines`` appears in no other loader, and
      ``held_out_genes`` are removed from train and val as well.
    * :class:`~geneflow.data.splits.PerturbationSplitSpec` — a **perturbation** split within one
      context, for fine-tuning on KOLF2.1J. All three sides share that context's control
      population, which is the point: the model is meant to know the context and not the
      knockdown.

    Three things are fitted here, and all three are fitted on the training side only — the gene
    panel (:func:`~geneflow.data.preprocessing.select_genes`), the latent basis, and nothing
    else. The latent basis is additionally *cached and shared*: see :func:`latent_basis_path`.
    Fitting a second PCA for the fine-tuning stage would give it a differently rotated space, and
    the pretrained weights loaded into it would describe a space that no longer exists.

    Args:
        cfg: The resolved config. Reads ``data``/``datasets`` (which files), ``model.latent_space``
            (which latent space, and its cache), ``data.preprocessing.n_highly_variable`` (the
            panel) and ``train.batch_size``/``num_workers``/``seed``.
        split: The split to build loaders for, from :mod:`geneflow.data.splits`.

    Returns:
        A mapping with keys ``train``, ``val`` and ``test``. A side the split leaves empty still
        gets a loader, with no items, so a caller does not have to branch.
    """
    specs = _specs_for_split(cfg, split)
    # The axis spans every dataset the *config* declares, not only the ones this split reads.
    # Stage one reads Replogle and stage two reads KOLF2.1J, and the two have to agree: the
    # latent basis is fitted once and reused, so a per-split axis would hand the stages
    # differently rotated spaces. Narrowing applies to what is read off disk, never to the axis.
    gene_space = _shared_gene_space(specs_from_config(cfg))
    population = _load_for_split(specs, split, gene_space)
    sides = _narrow_to_split(population, split)

    axis = population.feature_names or gene_space
    if panel is not None:
        # Pinned by the caller. The selection is otherwise made on each split's own training
        # side, which is right for a single run and wrong for a sweep: scripts/context_scaling.py
        # varies the training side on purpose, so every point would select a different panel and
        # the shared basis — the thing that makes the points comparable — would be refused.
        missing = [gene for gene in panel if gene not in set(axis)]
        if missing:
            raise ValueError(
                f"the pinned panel names {len(missing)} genes this split's axis does not carry, "
                f"e.g. {missing[:5]}; a panel can only be pinned across splits that share a gene "
                "axis"
            )
        panel = list(panel)
    else:
        cached = _panel_of_cached_basis(cfg)
        if cached is not None:
            # A cached basis already fixes the panel: its components ARE those genes, in that
            # order. Reselecting here from this split's own training side is what broke the
            # KOLF2.1J fine-tune — stage one selected 4,000 genes from the public donors and
            # stage two reselected 4,000 from the atlas, 2,666 of them different, and the basis
            # was then refused. Selecting again cannot be right whenever a basis exists: either
            # it agrees, and the work was wasted, or it disagrees, and the run cannot proceed.
            # So the basis decides, and a caller who wants another panel must point at a new
            # basis directory.
            # A config that asks for a DIFFERENT panel size is asking for a different panel, and
            # is refused rather than quietly overridden. Only a request that agrees on the size
            # defers to the basis — which is the two-stage case: stage two wants the same 4,000
            # genes, it just has no way to know which 4,000 without being told.
            requested = _panel_settings(cfg).get("n_highly_variable")
            if requested is not None and int(requested) != len(cached):
                raise ValueError(
                    f"the cached latent basis at {latent_basis_path(cfg)} was fitted over "
                    f"{len(cached)} genes and this run asks for {int(requested)}. A different "
                    "panel needs a different basis: point this run at a new basis directory, or "
                    "ask for the same number of genes."
                )
            missing = [gene for gene in cached if gene not in set(axis)]
            if missing:
                raise ValueError(
                    f"the cached latent basis at {latent_basis_path(cfg)} was fitted over "
                    f"{len(missing)} genes this run's axis does not carry, e.g. {missing[:5]}. "
                    "The axis has changed since the basis was fitted, so the two cannot be "
                    "reconciled: point this run at a new basis directory."
                )
            panel = list(cached)
            logger.info(
                "panel taken from the cached latent basis: %d genes (not reselected)", len(panel)
            )
        else:
            panel = _select_panel(cfg, sides["train"], axis)
    if panel != list(axis):
        sides = {
            name: _restrict_to_panel(side, axis, panel)
            for name, side in sides.items()
        }

    encoder = _latent_encoder(cfg, sides["train"], panel, basis_path=latent_basis_path(cfg))
    seed = _loader_seed(cfg, split)
    batch_size = int(cfg.get("train", {}).get("batch_size", 512))
    workers = int(cfg.get("train", {}).get("num_workers", 0))

    loaders: dict[str, DataLoader] = {}
    for offset, name in enumerate(SPLIT_SIDES):
        latent = _encode_population(encoder, sides[name], panel)
        dataset = PerturbSeqDataset.from_population(
            latent, rng=np.random.default_rng(seed + offset)
        )
        if len(dataset) == 0:
            logger.warning(
                "the %s side of this split has no (control, perturbed) pairs; its loader will "
                "yield nothing",
                name,
            )
        loaders[name] = _loader(
            dataset,
            batch_size=batch_size,
            shuffle=name == "train",
            num_workers=workers,
            seed=seed + offset,
        )
        logger.info(
            "%s: %d pairs over %d experiments in %d contexts",
            name,
            len(dataset),
            len(dataset.experiments),
            len(dataset.cell_lines),
        )
    return loaders


def latent_basis_path(cfg: Config) -> Path:
    """Where the *shared* latent basis for this run lives.

    The one invariant in this module that is not about memory: pretraining and fine-tuning must
    run in the same latent space. The encoder is fitted once, on the first stage's training side,
    written here, and reloaded by every later stage and fold. If it were re-fitted per stage, the
    second stage would get a basis rotated differently from the first — PCA's components are only
    defined up to the data they were fitted on — and the pretrained velocity field would be
    loaded into coordinates it was never trained in. Nothing would crash; the run would simply
    be meaningless.

    The path is ``<basis dir>/<latent cache key>.<ext>``, so the three latent spaces never share
    a file (a stale ``X_pca.npz`` read by a VAE run is the same failure one layer down). The
    directory comes from ``data.latents.basis``, or from the datasets' own ``latents.basis``
    entries, which must agree — two datasets naming different basis directories is exactly the
    two-spaces bug, declared in config.
    """
    from geneflow.utils.config import latent_cache_key

    kind = str(cfg.get("model", {}).get("latent_space", {}).get("kind", "pca"))
    suffix = _BASIS_SUFFIX.get(kind, ".npz")
    return _basis_dir(cfg) / f"{latent_cache_key(cfg)}{suffix}"


def _basis_dir(cfg: Config) -> Path:
    """The configured basis directory, insisting the datasets agree on one."""
    declared = (cfg.get("data", {}).get("latents", {}) or {}).get("basis")
    if declared:
        return Path(str(declared))

    per_dataset: dict[str, Path] = {}
    for name, entry in (cfg.get("datasets") or {}).items():
        block = (dict(entry).get("data", entry) or {}).get("latents") or {}
        if block.get("basis"):
            per_dataset[str(name)] = Path(str(block["basis"]))
    if len(set(per_dataset.values())) > 1:
        raise ValueError(
            "the datasets in this run name different latents.basis directories "
            f"({ {k: str(v) for k, v in per_dataset.items()} }), which would give each of them "
            "its own latent space; point them at one directory so the stages share a basis"
        )
    if per_dataset:
        return next(iter(per_dataset.values()))
    return DEFAULT_BASIS_DIR


# ------------------------------------------------------------------ which files, which contexts


def _split_contexts(split: SplitSpec | PerturbationSplitSpec) -> list[str]:
    """Every context a split mentions, whichever kind it is."""
    if isinstance(split, PerturbationSplitSpec):
        return [split.cell_line]
    return [*split.train_lines, *split.val_lines, *split.test_lines]


def _bare(context: str) -> str:
    return context.split(":", 1)[1] if ":" in context else context


def _specs_for_split(
    cfg: Config, split: SplitSpec | PerturbationSplitSpec
) -> list[DatasetSpec]:
    """The configured datasets this split actually touches.

    A joint config lists both datasets; a split over KOLF2.1J's perturbations has no business
    reading 2 GB of K562, so the specs are narrowed by the contexts the split names.
    """
    wanted = {_bare(name) for name in _split_contexts(split)}
    specs = [
        spec
        for spec in specs_from_config(cfg)
        if wanted & {_bare(context) for context in spec.contexts}
    ]
    if not specs:
        available = sorted(
            _bare(context) for spec in specs_from_config(cfg) for context in spec.contexts
        )
        raise KeyError(
            f"no configured dataset covers the contexts {sorted(wanted)}; the config has "
            f"{available}. A split's line names must match the dataset's contexts, bare or "
            "namespaced."
        )
    return specs


def _shared_gene_space(specs: Sequence[DatasetSpec]) -> list[str]:
    """One gene axis over every dataset in the run, read from ``var`` alone.

    ``load_population`` refuses contexts whose gene lists disagree — Replogle's own files differ,
    8,749 against 8,563 — so the axis has to be decided before anything is read. The intersection
    is the only honest choice here: a union would hand the encoder columns a dataset never
    measured, filled with a zero that means "no observation" and trains as if it meant "no
    expression".

    Callers pass every dataset the config declares, not the subset a given split reads, so the
    axis is a property of the run. Because the policy is intersection, widening the set of
    datasets can only narrow the axis — it never introduces a column some dataset lacks, so no
    caller ends up with genes to fill in.
    """
    axes = {spec.name: dataset_feature_axis(spec) for spec in specs}
    space = build_gene_space(axes, policy=GeneSpacePolicy.INTERSECTION)
    logger.info("shared gene space: %s", space.summary())
    return list(space.genes)


def _load_for_split(
    specs: Sequence[DatasetSpec],
    split: SplitSpec | PerturbationSplitSpec,
    gene_space: Sequence[str],
) -> PopulationData:
    """Read exactly the contexts and perturbations the split names, on one gene axis."""
    wanted = {_bare(name) for name in _split_contexts(split)}
    genes: list[str] | None = None
    if isinstance(split, PerturbationSplitSpec):
        # The cheap path the out-of-core reader was built for: the unwanted knockdowns are never
        # read off disk at all. Controls come regardless, which every side needs.
        genes = sorted(
            {*split.train_perturbations, *split.val_perturbations, *split.test_perturbations}
        )

    populations: dict[str, PopulationData] = {}
    for spec in specs:
        contexts = [c for c in spec.contexts if _bare(c) in wanted]
        populations[spec.name] = load_population(
            spec,
            contexts=contexts,
            target_genes=genes,
            gene_space=gene_space,
        )
    if len(populations) == 1:
        return next(iter(populations.values()))
    return merge_populations(populations, specs=list(specs))


def _resolve(name: str, available: Iterable[str]) -> str | None:
    """Match a split's context name against the loaded, dataset-namespaced contexts."""
    available = list(available)
    if name in available:
        return name
    matches = [context for context in available if _bare(context) == _bare(name)]
    if len(matches) > 1:
        raise ValueError(
            f"context {name!r} is ambiguous: {sorted(matches)} all carry that line name. Name it "
            "as dataset:line in the split."
        )
    return matches[0] if matches else None


def _narrow_to_split(
    population: PopulationData,
    split: SplitSpec | PerturbationSplitSpec,
) -> dict[str, PopulationData]:
    """Cut one loaded population into the three sides the split defines.

    Mirrors :func:`geneflow.evaluation.report.split_for_context` and
    :func:`~geneflow.evaluation.report.split_for_perturbations` rather than inventing a second
    convention: whatever the evaluation calls the held-out side, the loaders keep out of training.
    """
    if isinstance(split, PerturbationSplitSpec):
        context = _resolve(split.cell_line, population.control)
        if context is None:
            raise KeyError(
                f"the split's context {split.cell_line!r} is not among the loaded contexts "
                f"{sorted(population.control)}"
            )
        return {
            "train": population.subset(
                cell_lines=[context], target_genes=split.train_perturbations
            ),
            "val": population.subset(cell_lines=[context], target_genes=split.val_perturbations),
            "test": population.subset(cell_lines=[context], target_genes=split.test_perturbations),
        }

    sides: dict[str, PopulationData] = {}
    for name, lines in (
        ("train", split.train_lines),
        ("val", split.val_lines),
        ("test", split.test_lines),
    ):
        resolved = [_resolve(line, population.control) for line in lines]
        missing = [line for line, found in zip(lines, resolved, strict=True) if found is None]
        if missing:
            raise KeyError(
                f"the split's {name} lines {missing} are not among the loaded contexts "
                f"{sorted(population.control)}"
            )
        sides[name] = population.subset(
            cell_lines=[line for line in resolved if line],
            # Perturbations held out inside the training lines are unseen knockdowns, so they
            # are kept out of the side that is trained on *and* the side that selects the model.
            exclude_target_genes=split.held_out_genes if name != "test" else None,
        )
    return sides


# ------------------------------------------------------------------------------- panel + latents


def _population_matrix(population: PopulationData) -> tuple[np.ndarray, list[str]]:
    """Every cell of one side as one matrix, with its context per row.

    This is what "fitted on the training side only" means concretely: the only matrix any fit in
    this module ever sees is the one built from the training side's own populations.
    """
    blocks: list[np.ndarray] = []
    lines: list[str] = []
    for line in sorted(population.control):
        matrix = population.control[line]
        if matrix.shape[0]:
            blocks.append(matrix)
            lines += [line] * matrix.shape[0]
    for key in population.experiments:
        matrix = population.perturbed[key]
        if matrix.shape[0]:
            blocks.append(matrix)
            lines += [key.cell_line] * matrix.shape[0]
    if not blocks:
        return np.zeros((0, population.n_features if population.control else 0), np.float32), []
    return np.vstack(blocks).astype(np.float32), lines


def _panel_settings(cfg: Config) -> dict[str, Any]:
    """``preprocessing`` for the panel, from either config shape.

    A single-dataset config keeps it under ``data.preprocessing``. A ``datasets:`` config — which
    is how the two-stage regime declares both datasets so they share one gene axis — has no
    top-level ``data`` block at all, and reading only that one meant ``n_highly_variable`` was
    silently ignored and the panel quietly became the whole axis.

    The entries must agree on the panel, for the same reason they must agree on the basis
    directory: the panel is what the basis is defined over, and two stages selecting different
    panels is the two-spaces bug one layer up. Disagreement is refused rather than resolved.
    """
    if cfg.get("data"):
        return dict(cfg.get("data", {}).get("preprocessing", {}) or {})

    entries = cfg.get("datasets") or {}
    settings: dict[str, dict[str, Any]] = {}
    for name, raw in entries.items():
        block = dict(raw.get("data", raw))
        settings[str(name)] = dict(block.get("preprocessing", {}) or {})

    keys = ("n_highly_variable", "hvg_flavor")
    merged: dict[str, Any] = {}
    for key in keys:
        values = {name: s.get(key) for name, s in settings.items() if s.get(key) is not None}
        if len(set(values.values())) > 1:
            raise ValueError(
                f"the configured datasets disagree on preprocessing.{key}: {values}. The panel is "
                "what the latent basis is defined over, so every dataset in one run has to select "
                "the same one."
            )
        if values:
            merged[key] = next(iter(values.values()))
    return merged


def _select_panel(
    cfg: Config,
    train: PopulationData,
    feature_names: Sequence[str],
) -> list[str]:
    """The gene panel to encode over, chosen on the training side alone.

    ``data.preprocessing.n_highly_variable`` names the size. The flavor defaults to ``variance``
    rather than scanpy's ``seurat_v3`` because by this point the matrix has been normalised the
    way its dataset asks — log1p counts for the public lines, z-scored against same-batch NTCs for
    KOLF2.1J — and ``seurat_v3`` is defined on raw counts.
    """
    preprocessing = _panel_settings(cfg)
    n_top = preprocessing.get("n_highly_variable")
    if not n_top or int(n_top) >= len(feature_names):
        return list(feature_names)

    matrix, lines = _population_matrix(train)
    if matrix.shape[0] == 0:
        raise ValueError(
            "the training side of this split has no cells, so there is nothing to select genes "
            "on; check the split's lines against the loaded contexts"
        )
    panel = select_genes(
        matrix,
        n_top=int(n_top),
        flavor=str(preprocessing.get("hvg_flavor", "variance")),
        gene_names=list(feature_names),
        batches=lines,
    )
    logger.info(
        "selected %d of %d genes on the training side (%d cells, %d contexts)",
        len(panel),
        len(feature_names),
        matrix.shape[0],
        len(set(lines)),
    )
    return panel


def _restrict_to_panel(
    population: PopulationData,
    feature_names: Sequence[str],
    panel: Sequence[str],
) -> PopulationData:
    """Narrow every matrix of a population to the chosen panel, columns in panel order.

    The batch labels come through unchanged. They index CELLS, and narrowing the gene axis touches
    no cell, so carrying them is correct by construction -- and dropping them silently converted
    every downstream effect into a pooled difference while the loader's log still said "within
    batch". That is what happened: the grid passes a gene panel, so every run went through here.
    """
    return PopulationData(
        control={
            line: align_genes(matrix, feature_names, panel)
            for line, matrix in population.control.items()
        },
        perturbed={
            key: align_genes(matrix, feature_names, panel)
            for key, matrix in population.perturbed.items()
        },
        feature_names=list(panel),
        control_batch=population.control_batch,
        perturbed_batch=population.perturbed_batch,
    )


def _latent_encoder(
    cfg: Config,
    train: PopulationData,
    panel: Sequence[str],
    basis_path: Path,
) -> CellEncoder:
    """The fitted encoder this run's latents come from: cached if there is one, fitted if not.

    The cache is the mechanism behind the shared-basis guarantee in :func:`latent_basis_path`. A
    cached basis is *never* re-fitted, not even when this run's training side is larger — that is
    the whole point, and it is why the check below is an error rather than a refit: a basis over a
    different gene panel cannot be reused, and silently re-fitting one would put the two stages in
    two spaces.
    """
    block = dict(cfg.get("model", {}).get("latent_space", {}) or {})
    kind = str(block.get("kind", "pca"))
    name = kind
    if kind == "foundation":
        name = str((block.get("foundation", {}) or {}).get("name", "uce"))
    settings = dict(block.get(kind, {}) or {})
    encoder = build_encoder(name, **_encoder_kwargs(name, settings, panel))

    if not encoder.requires_fit:
        checkpoint = settings.get("checkpoint")
        if checkpoint:
            encoder.load_weights(str(checkpoint))
        return encoder

    if basis_path.exists():
        encoder.load_weights(basis_path)
        fitted_over = getattr(encoder, "gene_names", None)
        if fitted_over is not None and list(fitted_over) != list(panel):
            differing = sorted(set(panel) ^ set(fitted_over))
            detail = (
                f"same count ({len(panel)}) but {len(differing)} differing genes, e.g. "
                f"{differing[:5]}"
                if len(fitted_over) == len(panel)
                else f"fitted over {len(fitted_over)} genes, this run's panel has {len(panel)}"
            )
            raise ValueError(
                f"the cached latent basis at {basis_path} does not match this run's panel: "
                f"{detail}. Reusing it would read the columns as genes they are not; either point "
                "this run at the same panel (same datasets, same n_highly_variable, or pass "
                "panel= to build_dataloaders) or re-run every stage against a new basis "
                "directory — do not simply delete it, since the pretrained checkpoints describe "
                "this one."
            )
        logger.info("reusing the latent basis at %s; nothing is re-fitted", basis_path)
        return encoder

    matrix, _ = _population_matrix(train)
    if matrix.shape[0] == 0:
        raise ValueError(
            "the training side of this split has no cells to fit the latent space on; a basis "
            "fitted on anything else would be fitted on held-out data"
        )
    logger.info(
        "fitting the %s latent basis on %d training-side cells over %d genes -> %s",
        kind,
        matrix.shape[0],
        len(panel),
        basis_path,
    )
    encoder.fit(matrix, list(panel), **_fit_kwargs(kind, settings))
    basis_path.parent.mkdir(parents=True, exist_ok=True)
    encoder.save_weights(basis_path)
    return encoder


def _encoder_kwargs(
    name: str, settings: Mapping[str, object], panel: Sequence[str]
) -> dict[str, object]:
    """Constructor arguments for one latent space, from its config block."""
    if name == "pca":
        return {
            "latent_dim": int(settings.get("latent_dim", 128)),
            "whiten": bool(settings.get("whiten", True)),
        }
    if name == "vae":
        return {
            "n_genes": len(panel),
            "latent_dim": int(settings.get("latent_dim", 128)),
            "hidden_dims": tuple(int(w) for w in settings.get("hidden_dims", (1024, 512))),
            "likelihood": str(settings.get("likelihood", "nb")),
            "dropout": float(settings.get("dropout", 0.1)),
        }
    return {
        "checkpoint": settings.get("checkpoint"),
        "protein_embeddings": settings.get("protein_embeddings"),
        "latent_dim": int(settings.get("latent_dim", 1280)),
    }


def _fit_kwargs(kind: str, settings: Mapping[str, object]) -> dict[str, object]:
    """Fitting arguments the VAE takes and PCA does not."""
    if kind != "vae":
        return {}
    return {
        "epochs": int(settings.get("epochs", 100)),
        "batch_size": int(settings.get("batch_size", 512)),
        "lr": float(settings.get("lr", 1e-3)),
        "beta": float(settings.get("beta", 1.0)),
    }


def _encode_population(
    encoder: CellEncoder,
    population: PopulationData,
    panel: Sequence[str],
) -> PopulationData:
    """One side's populations, encoded cell by cell into the latent space.

    The structure is kept: a latent ``PopulationData`` with one control matrix per context and
    one perturbed matrix per experiment, which is what :meth:`PerturbSeqDataset.from_population`
    pairs from.
    """
    genes = list(panel)
    names = [f"latent_{i}" for i in range(encoder.latent_dim)]
    return PopulationData(
        control={
            line: encoder.encode(matrix, genes)
            if matrix.shape[0]
            else np.zeros((0, encoder.latent_dim), np.float32)
            for line, matrix in population.control.items()
        },
        perturbed={
            key: encoder.encode(matrix, genes)
            for key, matrix in population.perturbed.items()
            if matrix.shape[0]
        },
        feature_names=names,
        # One latent row per cell, in the same order, so the cell-indexed batch labels still line
        # up. Populations with no cells are dropped above, so their labels are dropped too.
        control_batch=population.control_batch,
        perturbed_batch=(
            {
                key: labels
                for key, labels in population.perturbed_batch.items()
                if key in population.perturbed and population.perturbed[key].shape[0]
            }
            if population.perturbed_batch
            else None
        ),
    )


# ------------------------------------------------------------------------------- the loaders


def _loader_seed(cfg: Config, split: SplitSpec | PerturbationSplitSpec) -> int:
    """One seed for shuffling and for the control draws, so a run is repeatable."""
    train = cfg.get("train", {}) or {}
    if train.get("seed") is not None:
        return int(train["seed"])
    return int((cfg.get("split", {}) or {}).get("seed", 0))


def _seed_worker(worker_id: int) -> None:
    """Give each worker its own numpy stream, derived from torch's per-worker seed.

    Without this every worker inherits the same :class:`numpy.random.Generator` state and draws
    the same control cells, so the pairing would repeat ``num_workers`` times per epoch.
    """
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None and hasattr(worker_info.dataset, "rng"):
        worker_info.dataset.rng = np.random.default_rng(seed)


def _loader(
    dataset: PerturbSeqDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_perturbations,
        generator=generator,
        worker_init_fn=_seed_worker if num_workers else None,
        drop_last=False,
    )


def _dataset_for_lines(
    cfg: Config,
    lines: Sequence[str],
    encoder: CellEncoder | None = None,
    panel: Sequence[str] | None = None,
) -> PerturbSeqDataset:
    """One :class:`PerturbSeqDataset` over the named contexts, for a one-off outside a split.

    :func:`build_dataloaders` does not call this — its three sides have to share one panel and
    one basis, and loading per side would read the files three times. This is for the scripts
    that want a single side (``scripts/run_baselines.py``, a notebook) and it reuses the run's
    cached basis rather than fitting a private one, for the reason in :func:`latent_basis_path`.
    """
    split = SplitSpec(train_lines=list(lines), val_lines=[], test_lines=[])
    specs = _specs_for_split(cfg, split)
    # The axis spans every dataset the *config* declares, not only the ones this split reads.
    # Stage one reads Replogle and stage two reads KOLF2.1J, and the two have to agree: the
    # latent basis is fitted once and reused, so a per-split axis would hand the stages
    # differently rotated spaces. Narrowing applies to what is read off disk, never to the axis.
    gene_space = _shared_gene_space(specs_from_config(cfg))
    population = _load_for_split(specs, split, gene_space)
    resolved_panel = list(panel) if panel is not None else _select_panel(
        cfg, population, population.feature_names or gene_space
    )
    if resolved_panel != (population.feature_names or gene_space):
        population = _restrict_to_panel(
            population, population.feature_names or gene_space, resolved_panel
        )
    encoder = encoder or _latent_encoder(
        cfg, population, resolved_panel, basis_path=latent_basis_path(cfg)
    )
    latent = _encode_population(encoder, population, resolved_panel)
    return PerturbSeqDataset.from_population(
        latent, rng=np.random.default_rng(_loader_seed(cfg, split))
    )


def load_kolf21j(
    path: str | Path,
    backed: bool = True,
    min_degs: int | None = 10,
    deg_counts: Mapping[str, int] | None = None,
) -> AnnData:
    """Load the KOLF2.1J iPSC Perturbation Cell Atlas.

    A single iPSC line at roughly 2.5M cells, 11,739 genes targeted, median ~5,000 UMIs per
    cell, harvested at day 6 across three batches. It is the dataset the flow matching is tested
    on before the thesis data arrives.

    Two things differ from the seven-line collection and both are handled here rather than
    silently:

    * **One context.** ``obs['cell_line']`` is constant, so
      :class:`~geneflow.data.splits.ContextHeldOutSplit` has nothing to hold out. Use
      :class:`~geneflow.data.splits.HeldOutPerturbationSplit` instead.
    * **Batch handling.** Cells are z-scored against the non-targeting controls of their own
      batch (:func:`~geneflow.data.preprocessing.zscore_against_ntc`), which needs
      ``obs['batch']`` and the NTC flag to survive loading.

    Args:
        path: Path to the atlas ``.h5ad``. The raw data is requested from the paper's
            corresponding author, not downloaded, so this never fetches anything.
        backed: Keep the matrix on disk. At 2.5M cells this is not optional in practice.
        min_degs: Keep only perturbations with at least this many differentially expressed
            genes; 1,332 of the targeted genes clear ten. ``None`` keeps everything.
        deg_counts: Per-perturbation DEG counts. Required when ``min_degs`` is set, since this
            function will not recompute differential expression on the fly.

    Returns:
        The atlas, filtered, with ``obs`` carrying ``target_gene``, ``batch`` and the control
        flag.
    """
    if min_degs is not None and deg_counts is None:
        raise ValueError(
            "min_degs was set but no deg_counts were given; point data.filter.deg_counts at the "
            "per-perturbation DEG table rather than having this recompute differential expression"
        )
    raise NotImplementedError(
        "load_kolf21j returns an AnnData and is superseded by load_population(spec), which reads "
        "the atlas out of core into a PopulationData. Use configs/data/kolf21j_atlas.yaml."
    )
