"""The X-Atlas/Orion parquet reader: token expansion, subsetting, caps and chunk boundaries.

Every fixture here is a synthetic parquet file written to match the schema ``docs/hpc.md``
records — a ``gene_token_id`` list, a ``gene_expression`` list and a ``gene_target`` string per
row — because the real files are 7.9M cells on the DTU cluster and cannot be a test dependency.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from geneflow.data.registry import DatasetSpec, ObsKeys, SplitPolicy
from geneflow.data.xatlas import (
    XAtlasSchemaError,
    expand_arrow,
    expand_tokens,
    gene_column_index,
    is_control,
    load_gene_metadata,
    read_xatlas,
)

GENES = ["AARS1", "BRCA1", "CDK2", "DDX3X", "EGFR"]


def make_spec(root: Path) -> DatasetSpec:
    """A spec shaped like the X-Atlas contexts: ``gene_target`` / ``Non-Targeting``."""
    return DatasetSpec(
        name="xatlas_orion",
        root=root,
        paths={"HEK293T": Path("HEK293T_000.parquet")},
        obs_keys=ObsKeys(target_gene="gene_target", cell_line="cell_line", batch="batch"),
        control_label="Non-Targeting",
        split=SplitPolicy(strategy="held_out_perturbation"),
    )


def write_cells(
    path: Path,
    rows: list[tuple[list[int], list[float], str]],
    row_group_size: int | None = None,
    extra: dict[str, list] | None = None,
) -> Path:
    """Write cells as the atlas does: two list columns plus ``gene_target``."""
    data = {
        "gene_token_id": [tokens for tokens, _, _ in rows],
        "gene_expression": [values for _, values, _ in rows],
        "gene_target": [target for _, _, target in rows],
    }
    data.update(extra or {})
    table = pa.table(data)
    pq.write_table(table, path, row_group_size=row_group_size or len(rows))
    return path


def write_metadata(path: Path, genes: list[str] = GENES, with_tokens: bool = True) -> Path:
    columns: dict[str, list] = {"gene_symbol": list(genes)}
    if with_tokens:
        columns["gene_token_id"] = list(range(len(genes)))
    pq.write_table(pa.table(columns), path)
    return path


# --- gene metadata ---------------------------------------------------------------------------


def test_gene_metadata_is_indexed_by_token_id(tmp_path: Path) -> None:
    """Rows out of token order are reordered, since expansion indexes by token."""
    pq.write_table(
        pa.table({"gene_symbol": ["CDK2", "AARS1", "BRCA1"], "gene_token_id": [2, 0, 1]}),
        tmp_path / "meta.parquet",
    )
    assert load_gene_metadata(tmp_path / "meta.parquet") == ["AARS1", "BRCA1", "CDK2"]


def test_gene_metadata_without_token_column_uses_row_order(tmp_path: Path) -> None:
    write_metadata(tmp_path / "meta.parquet", with_tokens=False)
    assert load_gene_metadata(tmp_path / "meta.parquet") == GENES


def test_gene_metadata_rejects_a_gap_in_the_token_ids(tmp_path: Path) -> None:
    pq.write_table(
        pa.table({"gene_symbol": ["A", "B"], "gene_token_id": [0, 7]}),
        tmp_path / "meta.parquet",
    )
    with pytest.raises(XAtlasSchemaError, match="complete 0..1 range"):
        load_gene_metadata(tmp_path / "meta.parquet")


def test_gene_metadata_rejects_an_unrecognised_schema(tmp_path: Path) -> None:
    pq.write_table(pa.table({"whatever": ["A"]}), tmp_path / "meta.parquet")
    with pytest.raises(XAtlasSchemaError, match="no gene-name column"):
        load_gene_metadata(tmp_path / "meta.parquet")


# --- token expansion -------------------------------------------------------------------------


def test_expand_tokens_places_values_at_their_gene_column() -> None:
    positions, names = gene_column_index(GENES, None)
    dense = expand_tokens([[0, 3], [4], []], [[2.0, 5.0], [7.0], []], positions, len(names))
    assert dense.dtype == np.float32
    np.testing.assert_array_equal(
        dense,
        np.array(
            [[2.0, 0.0, 0.0, 5.0, 0.0], [0.0, 0.0, 0.0, 0.0, 7.0], [0.0, 0.0, 0.0, 0.0, 0.0]],
            dtype=np.float32,
        ),
    )


def test_expand_arrow_agrees_with_the_row_wise_version() -> None:
    """The Arrow path is the one read_xatlas takes; it must not drift from the reference."""
    positions, names = gene_column_index(GENES, None)
    rows = [[0, 3], [4], [], [1, 2, 4]]
    values = [[2.0, 5.0], [7.0], [], [1.0, 2.0, 3.0]]
    np.testing.assert_array_equal(
        expand_arrow(pa.array(rows), pa.array(values), positions, len(names)),
        expand_tokens(rows, values, positions, len(names)),
    )


def test_expand_arrow_selects_rows_without_slicing_the_buffers() -> None:
    positions, names = gene_column_index(GENES, None)
    tokens = pa.array([[0], [1], [2], [3]])
    values = pa.array([[1.0], [2.0], [3.0], [4.0]])
    dense = expand_arrow(tokens, values, positions, len(names), rows=np.array([3, 1]))
    assert dense.shape == (2, 5)
    assert dense[0, 3] == pytest.approx(4.0)
    assert dense[1, 1] == pytest.approx(2.0)


def test_expand_arrow_handles_a_sliced_column() -> None:
    positions, names = gene_column_index(GENES, None)
    tokens = pa.array([[0], [1, 2], [4]]).slice(1, 2)
    values = pa.array([[9.0], [1.0, 2.0], [3.0]]).slice(1, 2)
    dense = expand_arrow(tokens, values, positions, len(names))
    np.testing.assert_array_equal(
        dense,
        np.array([[0.0, 1.0, 2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 3.0]], dtype=np.float32),
    )


def test_expand_arrow_rejects_mismatched_list_lengths() -> None:
    positions, names = gene_column_index(GENES, None)
    with pytest.raises(XAtlasSchemaError, match="do not share list lengths"):
        expand_arrow(pa.array([[0, 1]]), pa.array([[1.0]]), positions, len(names))


def test_expand_arrow_rejects_a_token_beyond_the_metadata() -> None:
    positions, names = gene_column_index(GENES, None)
    with pytest.raises(XAtlasSchemaError, match="token id outside"):
        expand_arrow(pa.array([[99]]), pa.array([[1.0]]), positions, len(names))


def test_expand_tokens_rejects_mismatched_list_lengths() -> None:
    positions, names = gene_column_index(GENES, None)
    with pytest.raises(XAtlasSchemaError, match="2 token ids but 1 values"):
        expand_tokens([[0, 1]], [[1.0]], positions, len(names))


def test_expand_tokens_rejects_a_token_beyond_the_metadata() -> None:
    positions, names = gene_column_index(GENES, None)
    with pytest.raises(XAtlasSchemaError, match="token id outside"):
        expand_tokens([[99]], [[1.0]], positions, len(names))


# --- gene subsetting -------------------------------------------------------------------------


def test_gene_column_index_follows_the_requested_order() -> None:
    positions, names = gene_column_index(GENES, ["EGFR", "AARS1"])
    assert names == ["EGFR", "AARS1"]
    # token 0 (AARS1) -> column 1, token 4 (EGFR) -> column 0, the rest dropped.
    np.testing.assert_array_equal(positions, np.array([1, -1, -1, -1, 0]))


def test_genes_absent_from_the_atlas_become_zero_columns() -> None:
    """Width must match what was asked for, or a downstream gene-space align narrows silently."""
    positions, names = gene_column_index(GENES, ["BRCA1", "NOT_IN_ATLAS"])
    dense = expand_tokens([[1, 4]], [[3.0, 9.0]], positions, len(names))
    np.testing.assert_array_equal(dense, np.array([[3.0, 0.0]], dtype=np.float32))


def test_read_xatlas_subsets_genes(tmp_path: Path) -> None:
    write_cells(
        tmp_path / "HEK293T_000.parquet",
        [([0, 1, 4], [1.0, 2.0, 3.0], "Non-Targeting"), ([2], [8.0], "CDK2")],
    )
    chunks = list(
        read_xatlas(
            [tmp_path / "HEK293T_000.parquet"],
            make_spec(tmp_path),
            genes=["CDK2", "AARS1"],
            gene_metadata=write_metadata(tmp_path / "meta.parquet"),
        )
    )
    assert len(chunks) == 1
    obs, expression = chunks[0]
    assert expression.shape == (2, 2)
    np.testing.assert_array_equal(
        expression, np.array([[0.0, 1.0], [8.0, 0.0]], dtype=np.float32)
    )
    assert list(obs["gene_target"]) == ["Non-Targeting", "CDK2"]


# --- chunk boundaries ------------------------------------------------------------------------


def test_chunks_follow_row_groups_and_align_obs_with_expression(tmp_path: Path) -> None:
    rows = [([token % 5], [float(token)], f"G{token % 3}") for token in range(10)]
    write_cells(tmp_path / "HEK293T_000.parquet", rows, row_group_size=4)
    chunks = list(
        read_xatlas(
            [tmp_path / "HEK293T_000.parquet"],
            make_spec(tmp_path),
            gene_metadata=write_metadata(tmp_path / "meta.parquet"),
        )
    )
    assert [len(obs) for obs, _ in chunks] == [4, 4, 2]
    for obs, expression in chunks:
        assert len(obs) == expression.shape[0]
        assert expression.shape[1] == len(GENES)
        assert list(obs.index) == list(range(len(obs)))
    stacked = np.vstack([expression for _, expression in chunks])
    assert stacked.shape == (10, 5)
    # Cell `token` recorded value `token` at gene `token % 5`.
    for cell in range(10):
        assert stacked[cell, cell % 5] == pytest.approx(float(cell))


def test_several_files_are_read_in_order(tmp_path: Path) -> None:
    write_cells(tmp_path / "a.parquet", [([0], [1.0], "AARS1")])
    write_cells(tmp_path / "b.parquet", [([1], [2.0], "BRCA1")])
    chunks = list(
        read_xatlas(
            [tmp_path / "a.parquet", tmp_path / "b.parquet"],
            make_spec(tmp_path),
            gene_metadata=write_metadata(tmp_path / "meta.parquet"),
        )
    )
    assert [list(obs["gene_target"]) for obs, _ in chunks] == [["AARS1"], ["BRCA1"]]


def test_a_row_group_emptied_by_the_cap_is_skipped_not_yielded(tmp_path: Path) -> None:
    rows = [([0], [1.0], "AARS1")] * 6
    write_cells(tmp_path / "HEK293T_000.parquet", rows, row_group_size=2)
    chunks = list(
        read_xatlas(
            [tmp_path / "HEK293T_000.parquet"],
            make_spec(tmp_path),
            max_cells_per_group=3,
            gene_metadata=write_metadata(tmp_path / "meta.parquet"),
        )
    )
    assert [len(obs) for obs, _ in chunks] == [2, 1]
    assert all(len(obs) > 0 for obs, _ in chunks)


# --- per-group cap ---------------------------------------------------------------------------


def test_cap_applies_per_perturbation_group(tmp_path: Path) -> None:
    rows = [([index % 5], [1.0], f"G{index % 2}") for index in range(12)]
    write_cells(tmp_path / "HEK293T_000.parquet", rows, row_group_size=5)
    chunks = list(
        read_xatlas(
            [tmp_path / "HEK293T_000.parquet"],
            make_spec(tmp_path),
            max_cells_per_group=2,
            gene_metadata=write_metadata(tmp_path / "meta.parquet"),
        )
    )
    obs = pd.concat([chunk for chunk, _ in chunks], ignore_index=True)
    assert obs["gene_target"].value_counts().to_dict() == {"G0": 2, "G1": 2}


def test_cap_counts_controls_as_their_own_group(tmp_path: Path) -> None:
    rows = [([0], [1.0], "Non-Targeting")] * 5 + [([1], [1.0], "CDK2")] * 5
    write_cells(tmp_path / "HEK293T_000.parquet", rows)
    chunks = list(
        read_xatlas(
            [tmp_path / "HEK293T_000.parquet"],
            make_spec(tmp_path),
            max_cells_per_group=3,
            gene_metadata=write_metadata(tmp_path / "meta.parquet"),
        )
    )
    obs = pd.concat([chunk for chunk, _ in chunks], ignore_index=True)
    assert obs["gene_target"].value_counts().to_dict() == {"Non-Targeting": 3, "CDK2": 3}


def test_cap_stops_before_opening_the_remaining_files(tmp_path: Path) -> None:
    """The point of the cap: a population without touching all 223 files."""
    write_cells(tmp_path / "a.parquet", [([0], [1.0], "AARS1")] * 4)
    missing = tmp_path / "does_not_exist.parquet"
    chunks = list(
        read_xatlas(
            [tmp_path / "a.parquet", missing],
            make_spec(tmp_path),
            max_cells_per_group=2,
            gene_metadata=write_metadata(tmp_path / "meta.parquet"),
        )
    )
    assert sum(len(obs) for obs, _ in chunks) == 2


def test_no_cap_keeps_every_cell(tmp_path: Path) -> None:
    write_cells(tmp_path / "a.parquet", [([0], [1.0], "AARS1")] * 7, row_group_size=3)
    chunks = list(
        read_xatlas(
            [tmp_path / "a.parquet"],
            make_spec(tmp_path),
            gene_metadata=write_metadata(tmp_path / "meta.parquet"),
        )
    )
    assert sum(len(obs) for obs, _ in chunks) == 7


# --- control label ---------------------------------------------------------------------------


def test_control_label_comes_from_the_spec_and_ignores_case(tmp_path: Path) -> None:
    spec = make_spec(tmp_path)
    labels = ["Non-Targeting", "non-targeting", " NON-TARGETING ", "CDK2"]
    obs = pd.DataFrame({"gene_target": labels})
    np.testing.assert_array_equal(is_control(obs, spec).to_numpy(), [True, True, True, False])


def test_a_different_control_label_in_the_spec_is_honoured(tmp_path: Path) -> None:
    spec = DatasetSpec(
        name="xatlas_orion",
        root=tmp_path,
        paths={"HEK293T": Path("a.parquet")},
        obs_keys=ObsKeys(target_gene="gene_target", cell_line=None),
        control_label="NTC",
        split=SplitPolicy(strategy="held_out_perturbation"),
    )
    obs = pd.DataFrame({"gene_target": ["NTC", "Non-Targeting"]})
    np.testing.assert_array_equal(is_control(obs, spec).to_numpy(), [True, False])


def test_a_renamed_perturbation_column_is_read_from_the_spec(tmp_path: Path) -> None:
    write_cells(tmp_path / "a.parquet", [([0], [1.0], "ignored")], extra={"target": ["CDK2"]})
    spec = DatasetSpec(
        name="xatlas_orion",
        root=tmp_path,
        paths={"HEK293T": Path("a.parquet")},
        obs_keys=ObsKeys(target_gene="target", cell_line=None),
        control_label="Non-Targeting",
        split=SplitPolicy(strategy="held_out_perturbation"),
    )
    chunks = list(
        read_xatlas(
            [tmp_path / "a.parquet"],
            spec,
            gene_metadata=write_metadata(tmp_path / "meta.parquet"),
        )
    )
    assert list(chunks[0][0].columns) == ["target"]


# --- obs columns and schema failures -----------------------------------------------------------


def test_obs_carries_the_spec_columns_that_exist(tmp_path: Path) -> None:
    write_cells(
        tmp_path / "a.parquet",
        [([0], [1.0], "CDK2")],
        extra={"batch": ["b1"], "unrelated": ["x"]},
    )
    obs, _ = next(
        read_xatlas(
            [tmp_path / "a.parquet"],
            make_spec(tmp_path),
            gene_metadata=write_metadata(tmp_path / "meta.parquet"),
        )
    )
    # cell_line is named by the spec but absent from the file; unrelated is present but unasked.
    assert list(obs.columns) == ["gene_target", "batch"]


def test_requested_obs_columns_must_exist(tmp_path: Path) -> None:
    write_cells(tmp_path / "a.parquet", [([0], [1.0], "CDK2")])
    with pytest.raises(XAtlasSchemaError, match="requested obs columns"):
        list(
            read_xatlas(
                [tmp_path / "a.parquet"],
                make_spec(tmp_path),
                gene_metadata=write_metadata(tmp_path / "meta.parquet"),
                obs_columns=["nope"],
            )
        )


def test_a_file_without_the_token_columns_fails_loudly(tmp_path: Path) -> None:
    pq.write_table(pa.table({"gene_target": ["CDK2"]}), tmp_path / "a.parquet")
    with pytest.raises(XAtlasSchemaError, match="missing"):
        list(
            read_xatlas(
                [tmp_path / "a.parquet"],
                make_spec(tmp_path),
                gene_metadata=write_metadata(tmp_path / "meta.parquet"),
            )
        )


def test_gene_metadata_is_required(tmp_path: Path) -> None:
    write_cells(tmp_path / "a.parquet", [([0], [1.0], "CDK2")])
    with pytest.raises(XAtlasSchemaError, match="needs the gene metadata"):
        list(read_xatlas([tmp_path / "a.parquet"], make_spec(tmp_path)))


def test_a_preloaded_gene_list_is_accepted(tmp_path: Path) -> None:
    write_cells(tmp_path / "a.parquet", [([2], [4.0], "CDK2")])
    obs, expression = next(
        read_xatlas([tmp_path / "a.parquet"], make_spec(tmp_path), gene_metadata=GENES)
    )
    assert expression[0, 2] == pytest.approx(4.0)
    assert len(obs) == 1
