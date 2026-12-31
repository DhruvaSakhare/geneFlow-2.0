"""The figure summaries: every storage layout gives the same cells, and noise reads as noise."""

import h5py
import numpy as np
import pytest
import scipy.sparse as sp

from scripts.figures import describe_line as dl
from scripts.figures.describe_effects import size_and_signal


@pytest.fixture
def counts():
    return np.random.default_rng(0).poisson(0.6, (97, 31)).astype(np.float32)


@pytest.mark.parametrize("layout", ["dense", "csr", "csc"])
def test_every_layout_reads_the_same_cells(tmp_path, counts, layout):
    rows = np.array([0, 3, 41, 42, 96])
    with h5py.File(tmp_path / "x.h5", "w") as handle:
        if layout == "dense":
            X = handle.create_dataset("X", data=counts)
        else:
            matrix = sp.csr_matrix(counts) if layout == "csr" else sp.csc_matrix(counts)
            X = handle.create_group("X")
            X.attrs["shape"] = counts.shape
            for name in ("data", "indices", "indptr"):
                X[name] = getattr(matrix, name)
        # Block sizes that do not divide the data, so rows and columns straddle the boundaries.
        reader, size = {
            "dense": (dl.read_dense, 10),
            "csr": (dl.read_csr, 10),
            "csc": (dl.read_csc, 37),
        }[layout]
        matrix, totals, detected = reader(X, rows, size)
    np.testing.assert_array_equal(matrix.toarray(), counts[rows])
    np.testing.assert_allclose(totals, counts.sum(axis=1))
    np.testing.assert_array_equal(detected, (counts > 0).sum(axis=1))


def test_cells_and_batches_per_target():
    names, cells, batches = dl.per_target(np.array(list("aabbb")), np.array(list("xyxxx")))
    assert list(names) == ["a", "b"]
    assert list(cells) == [2, 3]
    assert list(batches) == [2, 1]


def test_a_control_label_that_matches_nothing_stops_the_run():
    with pytest.raises(SystemExit, match="no cell is labelled"):
        dl.choose_rows(
            np.array(["1", "2"]), "non-targeting", [], 1, 1, 1, np.random.default_rng(0)
        )


def test_strong_cells_are_drawn_but_kept_out_of_the_core():
    targets = np.array(["ctl"] * 50 + ["weak"] * 500 + ["big"] * 40)
    rows, core = dl.choose_rows(targets, "ctl", ["big"], 20, 10, 30, np.random.default_rng(0))
    assert core.sum() == 30
    assert (targets[rows] == "big").sum() == 30
    assert set(targets[rows[~core]]) == {"big"}


def test_many_batches_explain_nothing_of_noise():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(5000, 1))
    assert dl.categorical_share(noise, rng.integers(0, 250, 5000))[0] < 0.01
    labels = np.repeat([0, 1], 2500)
    assert dl.categorical_share(labels[:, None] * 1.0, labels)[0] == pytest.approx(1)


def test_neighbour_enrichment_is_one_when_mixed():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 20, 4000)
    mixed = dl.neighbour_enrichment(rng.integers(0, 4000, (4000, 30)), labels)
    assert mixed.mean() == pytest.approx(1, abs=0.05)


def test_signal_ignores_noise_that_the_norm_does_not():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 200, 1000))
    out = size_and_signal((a + b) / 2, a, b)
    assert out["rms"].mean() == pytest.approx(0.707, abs=0.01)
    assert out["signal"].mean() == pytest.approx(0, abs=0.01)
    assert out["halves_r"].mean() == pytest.approx(0, abs=0.01)


def test_embed_runs_and_only_the_core_enters_the_statistics():
    pytest.importorskip("umap")
    rng = np.random.default_rng(0)
    genes = np.array(dl.S_GENES + dl.G2M_GENES + [f"g{i}" for i in range(2500)])
    matrix = sp.csr_matrix(rng.poisson(1.0, (400, len(genes))).astype(np.float32))
    core = np.arange(400) < 350
    batch = rng.integers(0, 4, 400).astype(str)
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    out = dl.embed(matrix, genes, core, batch, rng.random(400) < 0.2, totals, None, 0)
    assert out["umap"].shape == (400, 2)
    assert out["mixing_batch"].shape == (350,)
    assert 0 <= out["share_batch"] < 0.05
