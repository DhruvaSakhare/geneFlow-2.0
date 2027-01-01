"""The streaming projection must give what holding every cell in memory would give."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from scripts.figures.embed_all import (
    Projection,
    columns_needed,
    cycle_reference,
    runs,
    sample_rows,
)

N, WIDTH = 400, 60


def fixture(seed: int = 0):
    rng = np.random.default_rng(seed)
    counts = sp.csr_matrix(rng.poisson(0.6, size=(N, WIDTH)).astype(np.float32))
    totals = np.asarray(counts.sum(axis=1)).ravel()
    basis = {
        "hvg": np.sort(rng.choice(WIDTH, 12, replace=False)),
        "components": rng.normal(size=(50, 12)).astype(np.float32),
        "cycle": [np.array([1, 2, 3]), np.array([4, 5])],
        "reference": [np.array([20, 21, 22, 23]), np.array([30, 31])],
        "share": 0.5,
    }
    basis["offset"] = np.zeros(50, dtype=np.float32)
    return counts, totals, basis


def direct(counts, totals, basis):
    """What the whole matrix in memory gives: normalise, log, pick genes, project."""
    values = np.log1p(np.asarray(counts.todense()) / totals[:, None] * 1e4)
    pcs = values[:, basis["hvg"]] @ basis["components"].T
    cycle = np.column_stack([
        values[:, genes].mean(axis=1) - values[:, reference].mean(axis=1)
        for genes, reference in zip(basis["cycle"], basis["reference"], strict=True)])
    return pcs, cycle


@pytest.mark.parametrize("block", [1, 7, N // 3, N])
def test_row_blocks_agree_with_the_whole_matrix(block):
    counts, totals, basis = fixture()
    want_pcs, want_cycle = direct(counts, totals, basis)
    project = Projection(basis, N, WIDTH)
    for start in range(0, N, block):
        rows = np.arange(start, min(start + block, N))
        project.add_rows(rows, counts[rows], totals[rows])
    pcs, cycle, phase = project.finish()
    assert np.allclose(pcs, want_pcs, atol=1e-4)
    assert np.allclose(cycle, want_cycle, atol=1e-5)
    assert set(np.unique(phase)) <= {"G1", "S", "G2M"}


@pytest.mark.parametrize("group", [1, 5, WIDTH])
def test_column_groups_agree_with_row_blocks(group):
    """Reading a column-compressed file gene by gene must land in the same place."""
    counts, totals, basis = fixture()
    want_pcs, want_cycle = direct(counts, totals, basis)
    columns = columns_needed(basis, WIDTH)
    project = Projection(basis, N, WIDTH)
    for lo in range(0, len(columns), group):
        want = columns[lo : lo + group]
        project.add_columns(want, counts[:, want], totals)
    pcs, cycle, _ = project.finish()
    assert np.allclose(pcs, want_pcs, atol=1e-4)
    assert np.allclose(cycle, want_cycle, atol=1e-5)


def test_columns_needed_covers_genes_and_reference_set():
    _, _, basis = fixture()
    columns = columns_needed(basis, WIDTH)
    for part in (basis["hvg"], *basis["cycle"], *basis["reference"]):
        assert np.isin(part, columns).all()
    assert (np.diff(columns) > 0).all()


def test_a_cell_with_no_counts_does_not_divide_by_zero():
    counts, totals, basis = fixture()
    counts = counts.tolil()
    counts[3] = 0
    counts = counts.tocsr()
    totals[3] = 0
    project = Projection(basis, N, WIDTH)
    project.add_rows(np.arange(N), counts, totals)
    pcs, cycle, _ = project.finish()
    assert np.isfinite(pcs).all() and np.isfinite(cycle).all()
    assert (pcs[3] == 0).all()


def test_phase_follows_the_larger_score():
    _, _, basis = fixture()
    project = Projection(basis, 3, WIDTH)
    project.cycle = np.array([[-1.0, -2.0], [2.0, 1.0], [1.0, 3.0]], dtype=np.float32)
    assert list(project.finish()[2]) == ["G1", "S", "G2M"]


def test_runs_joins_neighbouring_rows_and_splits_distant_ones():
    assert runs(np.array([0, 1, 2, 500, 501]), gap=8) == [(0, 3), (500, 502)]
    assert runs(np.array([5])) == [(5, 6)]


def test_sample_rows_draws_blocks_only_from_the_kept_cells():
    unique = np.ones(10_000, dtype=bool)
    unique[:4_000] = False
    rows = sample_rows(unique, size=1_000, blocks=20, rng=np.random.default_rng(0))
    assert unique[rows].all()
    assert 500 <= len(rows) <= 1_000
    # Blocks, not scattered cells: most neighbouring picks are adjacent rows.
    assert (np.diff(rows) == 1).mean() > 0.9


def test_sample_rows_returns_everything_when_the_line_is_small():
    unique = np.array([True, False, True, True])
    assert list(sample_rows(unique, 100, 10, np.random.default_rng(0))) == [0, 2, 3]


def test_cycle_reference_is_expression_matched_and_excludes_the_set():
    rng = np.random.default_rng(0)
    means = np.linspace(0, 10, 500)
    wanted = [10, 11, 12]
    reference = cycle_reference(means, np.arange(500), wanted, ctrl=5, n_bins=25, rng=rng)
    assert not np.isin(reference, wanted).any()
    # Drawn from the same expression bin, so their means sit beside the set's.
    assert abs(means[reference].mean() - means[wanted].mean()) < 1.0


def test_dense_blocks_give_what_sparse_blocks_give():
    """Files store counts dense or sparse; the projection must not care which."""
    counts, totals, basis = fixture()
    want_pcs, want_cycle = direct(counts, totals, basis)
    project = Projection(basis, N, WIDTH)
    for start in range(0, N, 50):
        rows = np.arange(start, min(start + 50, N))
        project.add_rows(rows, np.asarray(counts[rows].todense()), totals[rows])
    pcs, cycle, _ = project.finish()
    assert np.allclose(pcs, want_pcs, atol=1e-4)
    assert np.allclose(cycle, want_cycle, atol=1e-5)
