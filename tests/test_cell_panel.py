"""The column-wise panel reader, and the normalisation that decides whether it means anything."""

from __future__ import annotations

import h5py
import numpy as np
import pytest
from scipy import sparse

from geneflow.data.cell_panel import (
    categorical_column,
    check_totals,
    choose_rows,
    read_cell_panel,
)


def _write(tmp_path, counts, targets, batches, genes, encoding="csc_matrix"):
    """A minimal h5ad holding raw counts as a CSC matrix, as the KOLF2.1J atlas does."""
    path = tmp_path / "cells.h5ad"
    matrix = sparse.csc_matrix(counts)
    with h5py.File(path, "w") as handle:
        group = handle.create_group("X")
        group.attrs["encoding-type"] = encoding
        group.attrs["encoding-version"] = "0.1.0"
        group.attrs["shape"] = np.array(counts.shape)
        group.create_dataset("data", data=matrix.data.astype(np.float32))
        group.create_dataset("indices", data=matrix.indices.astype(np.int32))
        group.create_dataset("indptr", data=matrix.indptr.astype(np.int64))
        obs = handle.create_group("obs")
        for name, values in (("gene_target", targets), ("channel", batches)):
            sub = obs.create_group(name)
            names = sorted(set(values))
            sub.create_dataset("categories", data=np.array(names, dtype="S32"))
            sub.create_dataset(
                "codes", data=np.array([names.index(v) for v in values], dtype=np.int32)
            )
        obs.create_dataset("total_counts", data=counts.sum(axis=1).astype(np.float32))
        var = handle.create_group("var")
        var.create_dataset("_index", data=np.array(genes, dtype="S32"))
    return path


@pytest.fixture
def atlas(tmp_path):
    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(8)]
    targets = ["NTC"] * 30 + ["A"] * 20 + ["B"] * 20 + ["C"] * 5
    batches = [f"ch{i % 3}" for i in range(len(targets))]
    counts = rng.poisson(4.0, size=(len(targets), len(genes))).astype(np.float64)
    counts[:, 0] += 50  # one loud gene, so the panel is not uniform
    return _write(tmp_path, counts, targets, batches, genes), genes, targets, counts


def test_the_cells_read_match_a_dense_normalisation_exactly(atlas):
    """The whole reader, against the obvious slow computation on the same counts.

    This is the test that matters: a column-wise scatter with a per-cell scale factor has three
    places to put an index wrong and every one of them produces a plausible matrix.
    """
    path, genes, targets, counts = atlas
    panel = ["G1", "G3", "G5"]
    data = read_cell_panel(
        str(path),
        panel,
        target_key="gene_target",
        batch_key="channel",
        var_key="_index",
        control_label="NTC",
        keep_cells_for=["A"],
    )
    columns = [genes.index(g) for g in panel]
    wanted = [i for i, t in enumerate(targets) if t in ("A", "NTC")]
    expected = np.log1p(
        counts[np.ix_(wanted, columns)] / counts[wanted].sum(axis=1, keepdims=True) * 1e4
    )
    assert data.genes == panel
    assert data.cells.shape == (len(wanted), len(panel))
    assert np.allclose(data.cells, expected, atol=1e-5)


def test_a_streamed_mean_divides_by_every_cell_not_only_the_nonzero_ones(atlas):
    """A sparse column never stores its zeros; the mean must still count those cells.

    Dividing by the number of STORED values would report the mean of the expressing cells and
    inflate every quiet gene — a plausible wrong number, so it gets a test with real zeros in it.
    """
    path, genes, targets, counts = atlas
    counts = counts.copy()
    rows = [i for i, t in enumerate(targets) if t == "B"]
    counts[rows[: len(rows) // 2], genes.index("G2")] = 0.0
    batches = [f"ch{i % 3}" for i in range(len(targets))]
    (path.parent / "zeros").mkdir(exist_ok=True)
    path = _write(path.parent / "zeros", counts, targets, batches, genes)
    data = read_cell_panel(
        str(path),
        ["G2"],
        target_key="gene_target",
        batch_key="channel",
        var_key="_index",
        control_label="NTC",
        keep_cells_for=["A"],
    )
    expected = np.log1p(
        counts[rows, genes.index("G2")] / counts[rows].sum(axis=1) * 1e4
    ).mean()
    assert data.means["B"][0] == pytest.approx(expected, rel=1e-5)
    assert data.mean_counts["B"] == len(rows)


def test_no_cap_is_the_default(atlas):
    """Both caps default to every cell. The module exists to make that affordable."""
    path, _, targets, _ = atlas
    data = read_cell_panel(
        str(path),
        ["G0"],
        target_key="gene_target",
        batch_key="channel",
        var_key="_index",
        control_label="NTC",
        keep_cells_for=["A", "B"],
    )
    assert data.population("A").shape[0] == targets.count("A")
    assert data.control_cells.shape[0] == targets.count("NTC")


def test_a_cap_samples_at_random_rather_than_taking_the_first_rows():
    """Taking the first n cells of a perturbation takes the channels it was sequenced in first.

    On an atlas ordered by channel that is a batch confound dressed as a thinning, so the cap
    samples. Checked by holding the batch labels against the row order.
    """
    targets = np.array(["A"] * 60 + ["NTC"] * 10)
    rows = choose_rows(targets, ["A"], "NTC", max_cells_per_group=20)
    taken = rows[rows < 60]
    assert taken.size == 20
    assert taken.max() >= 40, "a random sample of 20 of 60 reaching no further than row 40 is not"


def test_a_cap_leaves_a_small_population_alone():
    targets = np.array(["A"] * 5 + ["NTC"] * 4)
    rows = choose_rows(targets, ["A"], "NTC", max_cells_per_group=20, max_control_cells=20)
    assert rows.size == 9


def test_the_totals_column_must_really_be_the_row_sums():
    """A panel summing past the cell's stored total means the column is not these counts.

    No downstream number could reveal that, so it stops the run. The check can only see an excess,
    which is why it is stated as a necessary condition rather than a verification.
    """
    check_totals(np.array([5.0, 7.0]), np.array([10.0, 10.0]))
    with pytest.raises(SystemExit, match="not this matrix's row sum"):
        check_totals(np.array([50.0]), np.array([10.0]))
    with pytest.raises(SystemExit, match="total of zero or less"):
        check_totals(np.array([0.0]), np.array([0.0]))


def test_a_row_sparse_file_is_refused_rather_than_read_slowly(atlas, tmp_path):
    """Column slicing is only the cheap pattern on a column-sparse matrix."""
    path, genes, targets, counts = atlas
    batches = [f"ch{i % 3}" for i in range(len(targets))]
    (tmp_path / "csr").mkdir(exist_ok=True)
    other = _write(tmp_path / "csr", counts, targets, batches, genes, encoding="csr_matrix")
    with pytest.raises(SystemExit, match="not csc_matrix"):
        read_cell_panel(
            str(other),
            ["G0"],
            target_key="gene_target",
            batch_key="channel",
            var_key="_index",
            control_label="NTC",
            keep_cells_for=["A"],
        )


def test_a_panel_gene_the_file_does_not_have_is_dropped_and_an_empty_panel_refused(atlas):
    path, _, _, _ = atlas
    data = read_cell_panel(
        str(path),
        ["G0", "NOT_A_GENE"],
        target_key="gene_target",
        batch_key="channel",
        var_key="_index",
        control_label="NTC",
        keep_cells_for=["A"],
    )
    assert data.genes == ["G0"]
    with pytest.raises(SystemExit, match="none of the panel"):
        read_cell_panel(
            str(path),
            ["NOT_A_GENE"],
            target_key="gene_target",
            batch_key="channel",
            var_key="_index",
            control_label="NTC",
            keep_cells_for=["A"],
        )


def test_codes_past_the_category_names_stop_the_run(tmp_path):
    """The shape of the GSE264667 decode bug: out-of-range codes, never silently wrapped."""
    path = tmp_path / "bad.h5ad"
    with h5py.File(path, "w") as handle:
        obs = handle.create_group("obs")
        sub = obs.create_group("gene")
        sub.create_dataset("categories", data=np.array(["A", "B"], dtype="S8"))
        sub.create_dataset("codes", data=np.array([0, 1, 7], dtype=np.int32))
    with h5py.File(path, "r") as handle:
        with pytest.raises(SystemExit, match="past 2 category names"):
            categorical_column(handle["obs"], "gene")
