"""Reading the X-Atlas/Orion contexts, which arrive as parquet rather than ``.h5ad``.

Six of the project's eight cellular contexts are ``.h5ad`` files that AnnData will open backed.
HCT116 and HEK293T are not: they are 109 and 223 parquet files, 3.41M and 4.53M cells, and each
row is one cell holding two equal-length lists — ``gene_token_id`` and ``gene_expression`` — that
together are a sparse row over 38,606 genes. A separate table,
``xatlas_orion/metadata/gene_metadata.parquet``, says which gene each token id is.

Two consequences shape this module.

**It yields chunks, it does not return a matrix.** 4.53M cells x 38,606 genes dense in float32 is
roughly 700 GB; even one file's worth of HEK293T is some 90k cells, 14 GB dense. So
:func:`read_xatlas` is an iterator over (obs chunk, expression chunk) pairs, one row group at a
time, and the caller — :class:`~geneflow.models.predictor.PopulationData` assembly — decides what
to keep. Nothing here ever holds more than a single row group's dense expansion.

**The two knobs that make a population assemblable are pushed down here.** ``genes`` restricts the
expansion to a subset of columns, which is what makes a dense expansion affordable at all, and
``max_cells_per_group`` stops reading a perturbation once enough cells of it have been seen, which
is what makes a population assemblable without touching all 223 files. Both have to act *during*
the read; filtering after the fact would have already paid the memory.

Column names and the control label come from the :class:`~geneflow.data.registry.DatasetSpec`,
never from constants here — the control label alone is ``NTC``, ``control``, ``non-targeting`` and
``Non-Targeting`` across this project's sources, and a hardcoded one would silently classify every
control cell as a perturbation.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

if TYPE_CHECKING:  # pragma: no cover
    from geneflow.data.registry import DatasetSpec

#: Where the per-cell sparse expression lives, as the X-Atlas/Orion parquet files name it.
TOKEN_COLUMN = "gene_token_id"
EXPRESSION_COLUMN = "gene_expression"

#: Candidate column names in ``gene_metadata.parquet``, most specific first. The survey in
#: ``docs/hpc.md`` records that the file maps tokens to genes but not under which headings, so the
#: name is discovered rather than assumed, and an unrecognised file fails loudly below.
_GENE_NAME_COLUMNS = ("gene_symbol", "gene_name", "symbol", "gene", "gene_id", "ensembl_id")
_TOKEN_ID_COLUMNS = ("gene_token_id", "token_id", "gene_token", "token")


class XAtlasSchemaError(ValueError):
    """A parquet file does not look like X-Atlas/Orion.

    Raised rather than coped with: a missing ``gene_token_id`` means either the wrong files or a
    changed export, and guessing at that point would produce a silently misaligned gene space.
    """


def load_gene_metadata(path: str | Path) -> list[str]:
    """Read the token id -> gene ordering that a sparse row is expanded against.

    The returned list is indexed *by token id*: ``genes[token]`` is the gene that token means, so
    expanding a cell is ``dense[token] = value``. That requires the token ids to be the dense range
    ``0..n-1``; when the table carries an explicit token-id column it is used to place each gene,
    which also catches a file that is merely ordered differently from what the ids say.

    Args:
        path: ``xatlas_orion/metadata/gene_metadata.parquet``.

    Returns:
        Gene symbols or ids, in token order, length 38,606 for the published atlas.

    Raises:
        XAtlasSchemaError: If no gene-name column is recognised, or the token ids are not a
            complete ``0..n-1`` range (a gap would shift every gene after it).
    """
    table = pq.read_table(path)
    columns = set(table.column_names)

    name_column = next((c for c in _GENE_NAME_COLUMNS if c in columns), None)
    if name_column is None:
        raise XAtlasSchemaError(
            f"{path}: no gene-name column; looked for {_GENE_NAME_COLUMNS}, found "
            f"{sorted(columns)}"
        )
    names = [str(value) for value in table.column(name_column).to_pylist()]

    token_column = next((c for c in _TOKEN_ID_COLUMNS if c in columns), None)
    if token_column is None:
        # No ids: the file's own row order *is* the token order. Documented as the fallback so a
        # future export that adds the column is used rather than ignored.
        return names

    tokens = np.asarray(table.column(token_column).to_pylist(), dtype=np.int64)
    if tokens.size != len(names):
        raise XAtlasSchemaError(f"{path}: {tokens.size} token ids for {len(names)} gene names")
    expected = np.arange(len(names), dtype=np.int64)
    if not np.array_equal(np.sort(tokens), expected):
        raise XAtlasSchemaError(
            f"{path}: token ids are not a complete 0..{len(names) - 1} range; a gap or an offset "
            "would shift every gene after it"
        )
    ordered = [""] * len(names)
    for token, name in zip(tokens, names, strict=True):
        ordered[int(token)] = name
    return ordered


def gene_column_index(
    all_genes: Sequence[str], genes: Sequence[str] | None
) -> tuple[np.ndarray, list[str]]:
    """Map every token id to the column it lands in, or to -1 when it is dropped.

    This is the whole of the gene-subsetting mechanism, precomputed once per read rather than per
    cell: with it, expanding a row is a single fancy-index assignment, and restricting to 2,000
    genes costs the same per cell as restricting to none.

    Args:
        all_genes: Token-ordered gene names, from :func:`load_gene_metadata`.
        genes: Genes to keep, in the order the caller wants the columns. ``None`` keeps all.

    Returns:
        ``(positions, feature_names)``. ``positions`` has one entry per token id, holding that
        token's column or ``-1``; ``feature_names`` names the columns. Genes asked for but absent
        from ``all_genes`` are *kept as all-zero columns*, so the output width always matches what
        was requested and a downstream gene-space alignment is not silently narrowed.
    """
    if genes is None:
        return np.arange(len(all_genes), dtype=np.int64), list(all_genes)

    wanted = {gene: position for position, gene in enumerate(genes)}
    positions = np.full(len(all_genes), -1, dtype=np.int64)
    for token, gene in enumerate(all_genes):
        position = wanted.get(gene)
        if position is not None:
            positions[token] = position
    return positions, list(genes)


def expand_tokens(
    token_lists: Iterable[Sequence[int] | np.ndarray | None],
    value_lists: Iterable[Sequence[float] | np.ndarray | None],
    positions: np.ndarray,
    n_features: int,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Expand sparse (token, value) rows into a dense block, row by row.

    The row-wise reference version, kept for callers holding plain Python sequences (a handful of
    cells pulled out by hand, a fixture, a notebook). :func:`read_xatlas` uses
    :func:`expand_arrow` instead, which is the same expansion straight off Arrow's buffers.

    Args:
        token_lists: One sequence of token ids per cell.
        value_lists: The matching expression values.
        positions: From :func:`gene_column_index`; ``-1`` drops a token.
        n_features: Width of the output.
        dtype: ``float32``, because float64 doubles a cost that is already the binding one and the
            counts are small integers.

    Returns:
        ``(n_cells, n_features)``, zero where a gene was not recorded for that cell. Zero is the
        right fill: these are counts, and an unlisted gene was not detected.

    Raises:
        XAtlasSchemaError: If a cell's token and value lists differ in length, or a token id is
            outside the gene metadata's range — both mean the wrong metadata file for these
            parquet files, which no amount of care further down would recover from.
    """
    tokens = list(token_lists)
    values = list(value_lists)
    if len(tokens) != len(values):
        raise XAtlasSchemaError(
            f"{len(tokens)} token lists but {len(values)} expression lists in the same chunk"
        )

    dense = np.zeros((len(tokens), n_features), dtype=dtype)
    for row, (cell_tokens, cell_values) in enumerate(zip(tokens, values, strict=True)):
        if cell_tokens is None or len(cell_tokens) == 0:
            continue
        token_array = np.asarray(cell_tokens, dtype=np.int64)
        value_array = np.asarray(cell_values, dtype=dtype)
        if token_array.shape != value_array.shape:
            raise XAtlasSchemaError(
                f"cell {row}: {token_array.size} token ids but {value_array.size} values"
            )
        if token_array.size and (token_array.min() < 0 or token_array.max() >= positions.size):
            raise XAtlasSchemaError(
                f"cell {row}: token id outside 0..{positions.size - 1}; the gene metadata does "
                "not belong to these parquet files"
            )
        column = positions[token_array]
        keep = column >= 0
        if not keep.any():
            continue
        dense[row, column[keep]] = value_array[keep]
    return dense


def expand_arrow(
    tokens: pa.ChunkedArray | pa.Array,
    values: pa.ChunkedArray | pa.Array,
    positions: np.ndarray,
    n_features: int,
    rows: np.ndarray | None = None,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Expand two Arrow list columns into a dense block without materialising Python lists.

    This is the path :func:`read_xatlas` actually takes, and it exists for memory rather than for
    speed: ``to_pylist()`` on a 5,000-cell row group of ~2,000 detected genes each builds ten
    million Python ints, which measured larger than the dense block it was being expanded into.
    Arrow stores a list column as one flat values buffer plus offsets, so the whole row group
    becomes two numpy views and the scatter is a single vectorised assignment.

    Args:
        tokens: The ``gene_token_id`` column.
        values: The ``gene_expression`` column, with matching offsets.
        positions: From :func:`gene_column_index`; ``-1`` drops a token.
        n_features: Width of the output.
        rows: Row indices to keep, in output order. ``None`` keeps every row. Selecting here
            rather than slicing the table first avoids a copy of the values buffer.
        dtype: Output dtype.

    Returns:
        ``(n_rows, n_features)``, zero where a gene was not recorded for that cell.

    Raises:
        XAtlasSchemaError: If the two columns disagree on lengths or offsets, or a token id falls
            outside the gene metadata's range.
    """
    token_list = tokens.combine_chunks() if isinstance(tokens, pa.ChunkedArray) else tokens
    value_list = values.combine_chunks() if isinstance(values, pa.ChunkedArray) else values
    if len(token_list) != len(value_list):
        raise XAtlasSchemaError(
            f"{len(token_list)} token lists but {len(value_list)} expression lists in the same "
            "row group"
        )

    # `.offsets` is this array's own window of offsets but indexes the un-rebased `.values` child
    # buffer, so the two go together; `.flatten()` rebases and would not line up with `.offsets`.
    # Lengths are compared rather than offsets so an independently sliced column still matches.
    token_offsets = np.asarray(token_list.offsets, dtype=np.int64)
    value_offsets = np.asarray(value_list.offsets, dtype=np.int64)
    if not np.array_equal(np.diff(token_offsets), np.diff(value_offsets)):
        raise XAtlasSchemaError(
            "gene_token_id and gene_expression do not share list lengths; some cell has a "
            "different number of tokens than values"
        )

    flat_tokens = np.asarray(token_list.values, dtype=np.int64)
    flat_values = np.asarray(value_list.values).astype(dtype, copy=False)

    selected = np.arange(len(token_list)) if rows is None else np.asarray(rows, dtype=np.int64)
    dense = np.zeros((selected.size, n_features), dtype=dtype)
    if not selected.size:
        return dense

    starts = token_offsets[selected]
    lengths = token_offsets[selected + 1] - starts
    total = int(lengths.sum())
    if not total:
        return dense

    # One flat index over just the kept cells' slices, built without a Python loop: each kept
    # cell's run of positions is `start + 0..length`, which is `arange(total)` shifted per run.
    shift = starts - (np.cumsum(lengths) - lengths)
    flat_index = np.repeat(shift, lengths) + np.arange(total, dtype=np.int64)
    out_rows = np.repeat(np.arange(selected.size), lengths)

    taken = flat_tokens[flat_index]
    if taken.min() < 0 or taken.max() >= positions.size:
        raise XAtlasSchemaError(
            f"token id outside 0..{positions.size - 1}; the gene metadata does not belong to "
            "these parquet files"
        )
    column = positions[taken]
    keep = column >= 0
    dense[out_rows[keep], column[keep]] = flat_values[flat_index][keep]
    return dense


def read_xatlas(
    paths: Iterable[str | Path],
    spec: DatasetSpec,
    genes: Sequence[str] | None = None,
    max_cells_per_group: int | None = None,
    gene_metadata: str | Path | Sequence[str] | None = None,
    obs_columns: Sequence[str] | None = None,
) -> Iterator[tuple[pd.DataFrame, np.ndarray]]:
    """Stream an X-Atlas/Orion context as (obs chunk, expression chunk) pairs.

    One row group is read, expanded and yielded at a time, so peak memory is one row group's dense
    block and not the context's 3-4M cells. The caller keeps what it needs; see
    :class:`~geneflow.models.predictor.PopulationData`.

    Args:
        paths: Parquet files for one context, e.g. ``HEK293T_*.parquet``. Read in the order given;
            with ``max_cells_per_group`` set the order decides which cells are kept, so pass them
            sorted if reproducibility across runs matters.
        spec: Supplies the perturbation column (``spec.obs_keys.target_gene``) and the control
            label (``spec.control_label``). Both are read from the spec rather than assumed: the
            atlas's column is ``gene_target`` and its control label ``Non-Targeting``, neither of
            which matches the other six contexts.
        genes: Gene subset and column order. ``None`` expands all 38,606, which at ~90k cells a
            file is 14 GB a row group group and is only sensible for a small file.
        max_cells_per_group: Cap on cells kept per value of the perturbation column, the control
            group included. ``None`` keeps everything. Once every group seen has reached its cap
            the iterator stops early *without opening the remaining files* — the reason a
            population can be assembled from 223 files by touching a handful.
        gene_metadata: The metadata parquet, or an already-loaded token-ordered gene list. A list
            is accepted so a caller reading both contexts pays for it once.
        obs_columns: ``obs`` columns to carry through. Defaults to those the spec names
            (perturbation, cell line, batch, control flag) that the file actually has — carrying
            every column would drag the atlas's full per-cell metadata into memory alongside the
            expression.

    Yields:
        ``(obs, expression)``: a :class:`pandas.DataFrame` of ``len(obs)`` rows with a
        ``RangeIndex`` reset per chunk, and a ``(len(obs), n_features)`` ``float32`` array in the
        same row order. A chunk is never empty — a row group filtered down to nothing is skipped
        rather than yielded, so a consumer need not special-case it.

    Raises:
        XAtlasSchemaError: If a file lacks the token/expression columns or the perturbation
            column, or if no gene metadata was given.
    """
    if gene_metadata is None:
        raise XAtlasSchemaError(
            "read_xatlas needs the gene metadata: a sparse token list cannot be expanded without "
            "knowing how many genes there are or which token is which"
        )
    all_genes = (
        list(gene_metadata)
        if not isinstance(gene_metadata, (str, Path))
        else load_gene_metadata(gene_metadata)
    )
    positions, feature_names = gene_column_index(all_genes, genes)
    n_features = len(feature_names)

    target_key = spec.obs_keys.target_gene
    kept: dict[str, int] = {}

    for path in paths:
        parquet = pq.ParquetFile(path)
        available = set(parquet.schema_arrow.names)
        missing = {TOKEN_COLUMN, EXPRESSION_COLUMN, target_key} - available
        if missing:
            raise XAtlasSchemaError(
                f"{path}: missing {sorted(missing)}; found {sorted(available)}"
            )
        wanted_obs = _obs_columns(spec, available, obs_columns)
        columns = [TOKEN_COLUMN, EXPRESSION_COLUMN, *wanted_obs]

        for group in range(parquet.num_row_groups):
            table = parquet.read_row_group(group, columns=columns)
            obs = table.select(wanted_obs).to_pandas()
            labels = obs[target_key].astype(str)

            take = _rows_under_cap(labels, kept, max_cells_per_group)
            if take is not None:
                if not take.any():
                    continue
                obs = obs.loc[take.to_numpy()].reset_index(drop=True)
            else:
                obs = obs.reset_index(drop=True)
            if obs.empty:
                continue

            rows = take.to_numpy().nonzero()[0] if take is not None else None
            expression = expand_arrow(
                table.column(TOKEN_COLUMN),
                table.column(EXPRESSION_COLUMN),
                positions,
                n_features,
                rows=rows,
            )
            yield obs, expression

        if max_cells_per_group is not None and _all_groups_full(kept, max_cells_per_group):
            # Every perturbation seen so far is full. Stopping here is what keeps 223 files from
            # being opened; it does mean perturbations only present in later files are missed, so
            # a caller that needs a named perturbation should pass the files holding it.
            break


def is_control(obs: pd.DataFrame, spec: DatasetSpec) -> pd.Series:
    """Flag the non-targeting cells of a chunk, by the spec's label.

    Compared case-insensitively on the stripped string: the atlas writes ``Non-Targeting`` while
    this project's configs and cell-eval2 write ``non-targeting``, and a case mismatch here would
    leave a context with no controls at all — which reads as a missing cell line rather than as a
    label bug.
    """
    key = spec.obs_keys.target_gene
    label = str(spec.control_label).strip().casefold()
    return obs[key].astype(str).str.strip().str.casefold() == label


def _obs_columns(
    spec: DatasetSpec, available: set[str], requested: Sequence[str] | None
) -> list[str]:
    """Which ``obs`` columns to read, with the perturbation column always first and present."""
    key = spec.obs_keys.target_gene
    if requested is not None:
        missing = [column for column in requested if column not in available]
        if missing:
            raise XAtlasSchemaError(f"requested obs columns not in the file: {missing}")
        return [key, *[column for column in requested if column != key]]
    candidates = [
        spec.obs_keys.cell_line,
        spec.obs_keys.batch,
        spec.obs_keys.control_flag,
    ]
    return [key, *[c for c in candidates if c and c != key and c in available]]


def _rows_under_cap(
    labels: pd.Series, kept: dict[str, int], cap: int | None
) -> pd.Series | None:
    """Pick the rows of a chunk that still fit under the per-group cap, updating ``kept``.

    Returns ``None`` when there is no cap, so the caller can skip the row-selection work entirely
    rather than build an all-true mask over 90k rows.
    """
    if cap is None:
        for label, count in labels.value_counts().items():
            kept[str(label)] = kept.get(str(label), 0) + int(count)
        return None

    take = np.zeros(len(labels), dtype=bool)
    for position, label in enumerate(labels.to_numpy()):
        name = str(label)
        count = kept.get(name, 0)
        if count < cap:
            kept[name] = count + 1
            take[position] = True
    return pd.Series(take, index=labels.index)


def _all_groups_full(kept: dict[str, int], cap: int) -> bool:
    return bool(kept) and all(count >= cap for count in kept.values())
