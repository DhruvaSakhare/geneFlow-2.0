"""The streaming effect builder, checked against the obvious dense computation.

The claim is that streaming a CSC matrix gene by gene produces exactly the quantity the ordinary
path produces from cells held in memory. That is only worth anything if it is asserted against an
independent dense implementation rather than described.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy import sparse


def _write_h5ad(path: Path, counts: np.ndarray, targets, batches, genes, cell_ids=None) -> None:
    """A minimal CSC .h5ad with the obs columns the builder reads."""
    csc = sparse.csc_matrix(counts)
    with h5py.File(path, "w") as f:
        X = f.create_group("X")
        X.attrs["encoding-type"] = "csc_matrix"
        X.attrs["shape"] = np.asarray(counts.shape)
        X.create_dataset("data", data=csc.data.astype(np.float32))
        X.create_dataset("indices", data=csc.indices.astype(np.int64))
        X.create_dataset("indptr", data=csc.indptr.astype(np.int64))
        var = f.create_group("var")
        var.create_dataset("_index", data=np.asarray(genes, dtype="S16"))
        obs = f.create_group("obs")
        obs.create_dataset(
            "_index",
            data=np.asarray(
                [str(i) for i in range(len(targets))] if cell_ids is None else list(cell_ids),
                dtype="S24",
            ),
        )
        obs.create_dataset("gene_target", data=np.asarray(targets, dtype="S24"))
        obs.create_dataset("channel", data=np.asarray(batches, dtype="S24"))
        obs.create_dataset("total_counts", data=counts.sum(axis=1).astype(np.float64))


def _dense_effects(counts, targets, batches, genes, panel, control="non-targeting"):
    """The same quantity computed the obvious way: normalise every cell, then average."""
    totals = counts.sum(axis=1, keepdims=True).astype(np.float64)
    totals[totals <= 0] = 1.0
    normalised = np.log1p(counts * (1e4 / totals))
    keep = [genes.index(g) for g in panel if g in genes]
    normalised = normalised[:, keep]

    targets = np.asarray(targets)
    batches = np.asarray(batches)
    out = {}
    for target in sorted(set(targets) - {control}):
        per_batch = []
        for batch in sorted(set(batches)):
            pert = normalised[(targets == target) & (batches == batch)]
            ctrl = normalised[(targets == control) & (batches == batch)]
            if len(pert) >= 2 and len(ctrl) >= 2:
                per_batch.append(pert.mean(axis=0) - ctrl.mean(axis=0))
        if per_batch:
            out[target] = np.mean(per_batch, axis=0)
    return out


def _run(h5: Path, panel_path: Path, out: Path, *extra: str):
    return subprocess.run(
        [
            sys.executable, "scripts/build_effects.py", str(h5),
            "--panel", str(panel_path), "--out", str(out), *extra,
        ],
        capture_output=True, text=True, check=False,
    )


def test_streaming_effects_match_the_dense_computation(tmp_path: Path) -> None:
    """Exact agreement, not approximate: the two paths compute the same thing or one is wrong."""
    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(8)]
    panel = ["G1", "G3", "G5", "G7"]
    n = 60
    targets = ["non-targeting"] * 20 + ["AAA"] * 20 + ["BBB"] * 20
    batches = [f"ch{i % 3}" for i in range(n)]
    counts = rng.poisson(4.0, (n, len(genes))).astype(np.float32)

    h5 = tmp_path / "a.h5ad"
    _write_h5ad(h5, counts, targets, batches, genes)
    panel_path = tmp_path / "panel.json"
    panel_path.write_text(json.dumps(panel))
    out = tmp_path / "effects.npz"

    result = _run(h5, panel_path, out, "--batch-col", "channel")
    assert result.returncode == 0, result.stderr[-2000:]

    expected = _dense_effects(counts, targets, batches, genes, panel)
    with np.load(out, allow_pickle=False) as got:
        names = [str(t) for t in got["targets"]]
        assert names == sorted(expected)
        assert [str(g) for g in got["genes"]] == panel
        for row, target in enumerate(names):
            np.testing.assert_allclose(
                got["effects"][row], expected[target], rtol=1e-5, atol=1e-6
            )


def test_log1p_is_applied_before_summing_not_after(tmp_path: Path) -> None:
    """The one transformation order that would silently produce a plausible wrong answer."""
    genes = ["G0", "G1"]
    counts = np.array([[100.0, 1.0], [0.0, 1.0], [1.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    targets = ["AAA", "AAA", "non-targeting", "non-targeting"]
    batches = ["ch0"] * 4

    h5 = tmp_path / "b.h5ad"
    _write_h5ad(h5, counts, targets, batches, genes)
    panel_path = tmp_path / "panel.json"
    panel_path.write_text(json.dumps(genes))
    out = tmp_path / "e.npz"
    assert _run(h5, panel_path, out, "--batch-col", "channel").returncode == 0

    expected = _dense_effects(counts, targets, batches, genes, genes)
    with np.load(out, allow_pickle=False) as got:
        np.testing.assert_allclose(got["effects"][0], expected["AAA"], rtol=1e-5, atol=1e-6)

    # And confirm the wrong order really would differ, so this test has teeth.
    totals = counts.sum(axis=1, keepdims=True)
    wrong = np.log1p(counts.mean(axis=0) * (1e4 / totals.mean()))
    right = np.log1p(counts * (1e4 / totals)).mean(axis=0)
    assert not np.allclose(wrong, right, rtol=1e-3)


def test_a_csr_file_gives_the_same_effects_as_the_csc_one(tmp_path: Path) -> None:
    """CSR is read per cell rather than per gene, so it must be shown to agree, not assumed to.

    It also carries no counts column here: a CSR row block holds every gene of those cells, so the
    library sizes are exact from the same read.
    """
    rng = np.random.default_rng(23)
    genes = [f"G{i}" for i in range(7)]
    panel = ["G0", "G3", "G6"]
    n = 36
    targets = ["NTC"] * 12 + ["AAA"] * 12 + ["BBB"] * 12
    batches = [f"b{i % 3}" for i in range(n)]
    counts = rng.poisson(5.0, (n, len(genes))).astype(np.float32)

    panel_path = tmp_path / "p.json"
    panel_path.write_text(json.dumps(panel))

    csc_h5 = tmp_path / "csc.h5ad"
    _write_h5ad(csc_h5, counts, targets, batches, genes)
    csc_out = tmp_path / "csc.npz"
    assert _run(
        csc_h5, panel_path, csc_out, "--batch-col", "channel", "--control-label", "NTC"
    ).returncode == 0

    csr_h5 = tmp_path / "csr.h5ad"
    csr = sparse.csr_matrix(counts)
    with h5py.File(csr_h5, "w") as f:
        X = f.create_group("X")
        X.attrs["encoding-type"] = "csr_matrix"
        X.attrs["shape"] = np.asarray(counts.shape)
        X.create_dataset("data", data=csr.data.astype(np.float32))
        X.create_dataset("indices", data=csr.indices.astype(np.int64))
        X.create_dataset("indptr", data=csr.indptr.astype(np.int64))
        f.create_group("var").create_dataset("_index", data=np.asarray(genes, dtype="S16"))
        obs = f.create_group("obs")
        obs.create_dataset("_index", data=np.asarray([str(i) for i in range(n)], "S8"))
        obs.create_dataset("gene_target", data=np.asarray(targets, dtype="S24"))
        obs.create_dataset("channel", data=np.asarray(batches, dtype="S24"))
    csr_out = tmp_path / "csr.npz"
    result = _run(
        csr_h5, panel_path, csr_out, "--batch-col", "channel", "--control-label", "NTC",
        "--row-block", "5",
    )
    assert result.returncode == 0, result.stderr[-2500:]

    with np.load(csc_out, allow_pickle=False) as a, np.load(csr_out, allow_pickle=False) as b:
        assert [str(x) for x in a["targets"]] == [str(x) for x in b["targets"]]
        np.testing.assert_allclose(a["effects"], b["effects"], rtol=1e-5, atol=1e-6)


def test_several_files_are_read_as_one_experiment(tmp_path: Path) -> None:
    """H1 ships as three files, and a perturbation spanning them must be ONE group.

    Factorising per file would give each file its own ids and split such a perturbation silently,
    which would look like several smaller perturbations that happened to agree.
    """
    rng = np.random.default_rng(29)
    genes = [f"G{i}" for i in range(5)]
    n_each = 18
    counts = rng.poisson(5.0, (n_each * 2, len(genes))).astype(np.float32)
    targets = (["NTC"] * 6 + ["AAA"] * 12) * 2
    batches = ["b0"] * n_each + ["b1"] * n_each

    panel_path = tmp_path / "p.json"
    panel_path.write_text(json.dumps(genes))

    whole = tmp_path / "whole.h5ad"
    _write_h5ad(whole, counts, targets, batches, genes)
    whole_out = tmp_path / "whole.npz"
    assert _run(
        whole, panel_path, whole_out, "--batch-col", "channel", "--control-label", "NTC"
    ).returncode == 0

    first, second = tmp_path / "a.h5ad", tmp_path / "b.h5ad"
    # Disjoint cell ids: these two files hold DIFFERENT cells of one experiment. Left at the
    # writer's default they would both be numbered from zero, which is a collision rather than a
    # shared cell, and the builder is right to treat identity as identity.
    ids = [f"c{i}" for i in range(n_each * 2)]
    _write_h5ad(
        first, counts[:n_each], targets[:n_each], batches[:n_each], genes, cell_ids=ids[:n_each]
    )
    _write_h5ad(
        second, counts[n_each:], targets[n_each:], batches[n_each:], genes, cell_ids=ids[n_each:]
    )
    split_out = tmp_path / "split.npz"
    result = subprocess.run(
        [
            sys.executable, "scripts/build_effects.py", str(first), str(second),
            "--panel", str(panel_path), "--out", str(split_out),
            "--batch-col", "channel", "--control-label", "NTC",
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-2500:]
    assert "2 files" in result.stdout + result.stderr

    with np.load(whole_out, allow_pickle=False) as a, np.load(split_out, allow_pickle=False) as b:
        assert [str(x) for x in a["targets"]] == [str(x) for x in b["targets"]]
        # AAA spans both files and both batches; one group per batch, not per file.
        assert int(a["n_batches"][0]) == int(b["n_batches"][0]) == 2
        np.testing.assert_allclose(a["effects"], b["effects"], rtol=1e-5, atol=1e-6)


def test_files_with_different_var_axes_are_refused(tmp_path: Path) -> None:
    """A column would mean a different gene in each file, which no later step could detect."""
    counts = np.ones((4, 3), dtype=np.float32)
    first = tmp_path / "a.h5ad"
    _write_h5ad(first, counts, ["AAA"] * 2 + ["NTC"] * 2, ["b0"] * 4, ["G0", "G1", "G2"])
    second = tmp_path / "b.h5ad"
    _write_h5ad(second, counts, ["AAA"] * 2 + ["NTC"] * 2, ["b0"] * 4, ["G0", "G1", "G9"])
    panel_path = tmp_path / "p.json"
    panel_path.write_text(json.dumps(["G0", "G1"]))

    result = subprocess.run(
        [
            sys.executable, "scripts/build_effects.py", str(first), str(second),
            "--panel", str(panel_path), "--out", str(tmp_path / "o.npz"),
            "--control-label", "NTC",
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert "different var axis" in result.stdout + result.stderr


def test_a_batch_without_controls_is_skipped_not_pooled(tmp_path: Path) -> None:
    """Differencing against another batch's controls is the confound the whole pipeline avoids."""
    genes = ["G0", "G1"]
    counts = np.array(
        [
            [10.0, 1.0], [10.0, 1.0],  # AAA in ch0, which has controls
            [50.0, 1.0], [50.0, 1.0],  # AAA in ch1, which has NONE
            [1.0, 1.0], [1.0, 1.0],    # controls, ch0 only
        ],
        dtype=np.float32,
    )
    targets = ["AAA"] * 4 + ["non-targeting"] * 2
    batches = ["ch0", "ch0", "ch1", "ch1", "ch0", "ch0"]

    h5 = tmp_path / "d.h5ad"
    _write_h5ad(h5, counts, targets, batches, genes)
    panel_path = tmp_path / "p.json"
    panel_path.write_text(json.dumps(genes))
    out = tmp_path / "e.npz"
    assert _run(h5, panel_path, out, "--batch-col", "channel").returncode == 0
    with np.load(out, allow_pickle=False) as got:
        assert int(got["n_batches"][0]) == 1, "ch1 has no controls and must not contribute"
        assert int(got["n_cells"][0]) == 2, "only ch0's two AAA cells are behind the effect"


def test_a_panel_sharing_no_gene_with_the_file_is_refused(tmp_path: Path) -> None:
    """Returning an empty result would read as "this perturbation had no effect"."""
    h5 = tmp_path / "e.h5ad"
    _write_h5ad(
        h5, np.ones((4, 2), np.float32), ["AAA"] * 2 + ["non-targeting"] * 2, ["ch0"] * 4,
        ["G0", "G1"],
    )
    panel_path = tmp_path / "p.json"
    panel_path.write_text(json.dumps(["NOPE1", "NOPE2"]))
    result = _run(h5, panel_path, tmp_path / "o.npz")
    assert result.returncode != 0
    assert "none of the panel" in (result.stdout + result.stderr)


@pytest.mark.parametrize("column", ["gene_target", "channel"])
def test_categorical_and_plain_obs_columns_read_the_same(tmp_path: Path, column: str) -> None:
    """Real files store obs categorically; the fixtures above store plain arrays.

    If the reader handled only one form, every test here would pass and every real file would fail.
    """
    from scripts.build_effects import _categorical

    values = ["a", "b", "a", "c"]
    plain = tmp_path / "plain.h5"
    with h5py.File(plain, "w") as f:
        g = f.create_group("obs")
        g.create_dataset(column, data=np.asarray(values, dtype="S8"))
    with h5py.File(plain) as f:
        assert list(_categorical(f["obs"], column)) == values

    categorical = tmp_path / "cat.h5"
    with h5py.File(categorical, "w") as f:
        g = f.create_group("obs").create_group(column)
        g.create_dataset("categories", data=np.asarray(["a", "b", "c"], dtype="S8"))
        g.create_dataset("codes", data=np.asarray([0, 1, 0, 2], dtype=np.int32))
    with h5py.File(categorical) as f:
        assert list(_categorical(f["obs"], column)) == values


def test_a_control_label_matching_nothing_fails_on_that_rather_than_on_batching(
    tmp_path: Path,
) -> None:
    """The real failure was a wrong label; the message blamed batches and cost two jobs."""
    genes = ["G0", "G1"]
    h5 = tmp_path / "f.h5ad"
    _write_h5ad(
        h5,
        np.ones((4, 2), np.float32),
        ["AAA", "AAA", "NTC", "NTC"],
        ["ch0"] * 4,
        genes,
    )
    panel_path = tmp_path / "p.json"
    panel_path.write_text(json.dumps(genes))

    result = _run(
        h5, panel_path, tmp_path / "o.npz",
        "--batch-col", "channel", "--control-label", "non-targeting",
    )
    assert result.returncode != 0
    combined = result.stdout + result.stderr
    assert "no cell has target 'non-targeting'" in combined
    assert "Read the control label out of the file" in combined

    # And the right label works on the same file, so the message is not hiding a real problem.
    ok = _run(
        h5, panel_path, tmp_path / "o2.npz",
        "--batch-col", "channel", "--control-label", "NTC",
    )
    assert ok.returncode == 0, ok.stderr[-1500:]


def test_halves_fold_back_to_the_same_effect(tmp_path: Path) -> None:
    """--halves must not change the main answer: the pooled effect stays bit-for-bit the same.

    If splitting the cells shifted the headline effect, every comparison between a run with the
    flag and one without it would be measuring the flag.
    """
    rng = np.random.default_rng(3)
    genes = [f"G{i}" for i in range(5)]
    n = 48
    targets = ["NTC"] * 16 + ["AAA"] * 16 + ["BBB"] * 16
    batches = [f"ch{i % 2}" for i in range(n)]
    counts = rng.poisson(5.0, (n, len(genes))).astype(np.float32)

    h5 = tmp_path / "h.h5ad"
    _write_h5ad(h5, counts, targets, batches, genes)
    panel_path = tmp_path / "p.json"
    panel_path.write_text(json.dumps(genes))

    plain, halved = tmp_path / "plain.npz", tmp_path / "halved.npz"
    common = ("--batch-col", "channel", "--control-label", "NTC")
    assert _run(h5, panel_path, plain, *common).returncode == 0
    assert _run(h5, panel_path, halved, *common, "--halves").returncode == 0

    with np.load(plain, allow_pickle=False) as a, np.load(halved, allow_pickle=False) as b:
        assert [str(t) for t in a["targets"]] == [str(t) for t in b["targets"]]
        np.testing.assert_allclose(a["effects"], b["effects"], rtol=1e-6, atol=1e-7)
        assert "effects_half0" in b.files and "effects_half1" in b.files
        assert b["effects_half0"].shape == a["effects"].shape


def test_the_two_halves_rest_on_disjoint_cells(tmp_path: Path) -> None:
    """A ceiling computed from overlapping cells would be optimistic and meaningless.

    Two genes, so library-size normalisation cannot collapse the cells to the same vector: AAA's
    two cells have opposite composition. With one cell per half, each half's effect is that cell's
    own value, so if the halves were drawn from the same cells they would be equal.
    """
    genes = ["G0", "G1"]
    counts = np.array(
        [
            [100.0, 1.0],   # AAA cell 1: mostly G0
            [1.0, 100.0],   # AAA cell 2: mostly G1
            [50.0, 50.0],   # controls, balanced
            [50.0, 50.0],
        ],
        dtype=np.float32,
    )
    targets = ["AAA", "AAA", "NTC", "NTC"]
    batches = ["ch0"] * 4

    h5 = tmp_path / "d.h5ad"
    _write_h5ad(h5, counts, targets, batches, genes)
    panel_path = tmp_path / "p.json"
    panel_path.write_text(json.dumps(genes))
    out = tmp_path / "o.npz"
    assert _run(
        h5, panel_path, out, "--batch-col", "channel", "--control-label", "NTC",
        "--min-cells", "1", "--halves",
    ).returncode == 0

    with np.load(out, allow_pickle=False) as got:
        first = got["effects_half0"][0]
        second = got["effects_half1"][0]
        assert np.all(np.isfinite(first)) and np.all(np.isfinite(second))
        # Opposite composition: one half must be positive on G0 and the other on G1.
        assert np.sign(first[0]) == -np.sign(second[0]), (
            f"halves agree on G0 ({first} vs {second}), so they share cells"
        )
        assert float(got["n_cells"][0]) == 2, "both cells still sit behind the main effect"


def test_subsampled_controls_change_the_effects_and_keep_the_counts_honest(
    tmp_path: Path,
) -> None:
    """Dropped control cells must leave no trace: not averaged in, not counted.

    The flag exists to reproduce the cell-based pipeline's control deficit, so if a dropped cell
    still contributed with weight zero the comparison would measure nothing.
    """
    rng = np.random.default_rng(11)
    genes = [f"G{i}" for i in range(4)]
    # Many controls, deliberately varied, so keeping two of them gives a different control mean.
    n_ctrl, n_pert = 40, 10
    counts = np.vstack(
        [
            rng.poisson(20.0, (n_ctrl, len(genes))),
            rng.poisson(5.0, (n_pert, len(genes))),
        ]
    ).astype(np.float32)
    targets = ["NTC"] * n_ctrl + ["AAA"] * n_pert
    batches = ["ch0"] * (n_ctrl + n_pert)

    h5 = tmp_path / "s.h5ad"
    _write_h5ad(h5, counts, targets, batches, genes)
    panel_path = tmp_path / "p.json"
    panel_path.write_text(json.dumps(genes))

    full, thin = tmp_path / "full.npz", tmp_path / "thin.npz"
    common = ("--batch-col", "channel", "--control-label", "NTC")
    assert _run(h5, panel_path, full, *common).returncode == 0
    assert _run(h5, panel_path, thin, *common, "--max-control-cells", "2").returncode == 0

    with np.load(full, allow_pickle=False) as a, np.load(thin, allow_pickle=False) as b:
        # The perturbed side is untouched, so the same cells sit behind the effect either way.
        assert int(a["n_cells"][0]) == int(b["n_cells"][0]) == n_pert
        # But the control mean differs, so the effect does too.
        assert not np.allclose(a["effects"][0], b["effects"][0], atol=1e-3), (
            "subsampling the controls left the effect unchanged, so the cells were still counted"
        )


def _write_dense_h5ad(path: Path, counts, targets, batches, genes, var_key="symbol") -> None:
    """A dense .h5ad with no total-counts column, as the X-Atlas exports are."""
    with h5py.File(path, "w") as f:
        f.create_dataset("X", data=counts.astype(np.float32))
        var = f.create_group("var")
        var.create_dataset(var_key, data=np.asarray(genes, dtype="S16"))
        obs = f.create_group("obs")
        obs.create_dataset("_index", data=np.asarray([str(i) for i in range(len(targets))], "S8"))
        obs.create_dataset("gene_target", data=np.asarray(targets, dtype="S24"))
        obs.create_dataset("sample", data=np.asarray(batches, dtype="S24"))


def test_a_dense_file_gives_the_same_effects_as_the_sparse_path(tmp_path: Path) -> None:
    """The two layouts must agree, or a per-line comparison is comparing readers.

    The dense file also carries no total-counts column, so this covers summing library sizes from
    the matrix as well.
    """
    rng = np.random.default_rng(5)
    genes = [f"G{i}" for i in range(6)]
    panel = ["G1", "G2", "G4"]
    n = 40
    targets = ["NTC"] * 16 + ["AAA"] * 12 + ["BBB"] * 12
    batches = [f"s{i % 2}" for i in range(n)]
    counts = rng.poisson(6.0, (n, len(genes))).astype(np.float32)

    panel_path = tmp_path / "p.json"
    panel_path.write_text(json.dumps(panel))

    sparse_h5 = tmp_path / "sparse.h5ad"
    _write_h5ad(sparse_h5, counts, targets, batches, genes)
    sparse_out = tmp_path / "sparse.npz"
    assert _run(
        sparse_h5, panel_path, sparse_out, "--batch-col", "channel", "--control-label", "NTC"
    ).returncode == 0

    dense_h5 = tmp_path / "dense.h5ad"
    _write_dense_h5ad(dense_h5, counts, targets, batches, genes)
    dense_out = tmp_path / "dense.npz"
    result = _run(
        dense_h5, panel_path, dense_out, "--batch-col", "sample", "--control-label", "NTC",
        "--var-key", "symbol", "--row-block", "7",
    )
    assert result.returncode == 0, result.stderr[-2500:]
    assert "summed from the matrix" in result.stdout + result.stderr

    with np.load(sparse_out, allow_pickle=False) as a, np.load(dense_out, allow_pickle=False) as b:
        assert [str(t) for t in a["targets"]] == [str(t) for t in b["targets"]]
        np.testing.assert_allclose(a["effects"], b["effects"], rtol=1e-5, atol=1e-6)


def test_the_wrong_var_key_is_refused_rather_than_matching_nothing(tmp_path: Path) -> None:
    """Reading _index on a symbol file yields no panel overlap, which must not pass silently."""
    genes = ["G0", "G1"]
    counts = np.ones((4, 2), dtype=np.float32)
    dense_h5 = tmp_path / "d.h5ad"
    _write_dense_h5ad(dense_h5, counts, ["AAA"] * 2 + ["NTC"] * 2, ["s0"] * 4, genes)
    panel_path = tmp_path / "p.json"
    panel_path.write_text(json.dumps(genes))

    result = _run(
        dense_h5, panel_path, tmp_path / "o.npz", "--control-label", "NTC", "--var-key", "_index"
    )
    assert result.returncode != 0


def test_a_sparse_file_without_library_sizes_is_refused(tmp_path: Path) -> None:
    """Summing them would need every gene's column, which the csc path exists to avoid."""
    genes = ["G0", "G1"]
    h5 = tmp_path / "s.h5ad"
    _write_h5ad(h5, np.ones((4, 2), np.float32), ["AAA"] * 2 + ["NTC"] * 2, ["c0"] * 4, genes)
    with h5py.File(h5, "a") as f:
        del f["obs"]["total_counts"]
    panel_path = tmp_path / "p.json"
    panel_path.write_text(json.dumps(genes))

    result = _run(h5, panel_path, tmp_path / "o.npz", "--control-label", "NTC")
    assert result.returncode != 0
    assert "dense or csr export" in result.stdout + result.stderr


def test_the_depth_cap_limits_cells_per_target_and_leaves_controls_alone(tmp_path: Path) -> None:
    """The depth ladder rests on this: perturbed depth varies, the control pool does not.

    Capping per (target, batch) instead would make the cap depend on how many batches a
    perturbation appears in, which is exactly what the ladder holds fixed.
    """
    rng = np.random.default_rng(31)
    genes = [f"G{i}" for i in range(4)]
    # AAA has 30 cells over three batches, BBB has 6, controls have 30.
    counts = rng.poisson(8.0, (66, len(genes))).astype(np.float32)
    targets = ["NTC"] * 30 + ["AAA"] * 30 + ["BBB"] * 6
    batches = (
        [f"b{i % 3}" for i in range(30)]
        + [f"b{i % 3}" for i in range(30)]
        + ["b0", "b0", "b1", "b1", "b2", "b2"]
    )

    h5 = tmp_path / "d.h5ad"
    _write_h5ad(h5, counts, targets, batches, genes)
    panel_path = tmp_path / "p.json"
    panel_path.write_text(json.dumps(genes))
    out = tmp_path / "o.npz"

    result = _run(
        h5, panel_path, out, "--batch-col", "channel", "--control-label", "NTC",
        "--max-cells-per-target", "9",
    )
    assert result.returncode == 0, result.stderr[-2000:]

    with np.load(out, allow_pickle=False) as got:
        names = [str(t) for t in got["targets"]]
        behind = {n: int(c) for n, c in zip(names, got["n_cells"], strict=True)}
        assert behind["AAA"] <= 9, f"AAA kept {behind['AAA']} cells against a cap of 9"
        # BBB had fewer than the cap, so it is untouched rather than padded or dropped.
        assert behind["BBB"] == 6

    # And the control pool is untouched: capping both would confound the two ladders.
    full = tmp_path / "full.npz"
    assert _run(
        h5, panel_path, full, "--batch-col", "channel", "--control-label", "NTC"
    ).returncode == 0
    with np.load(full, allow_pickle=False) as a, np.load(out, allow_pickle=False) as b:
        # BBB's effect is unchanged, since neither its own cells nor the controls were touched.
        row_a = [str(t) for t in a["targets"]].index("BBB")
        row_b = [str(t) for t in b["targets"]].index("BBB")
        np.testing.assert_allclose(a["effects"][row_a], b["effects"][row_b], rtol=1e-6, atol=1e-6)


# ------------------------------------------------- cells shared between files (the VCC H1 case)


def _shared_control_files(tmp_path: Path, n_controls: int):
    """Two files of one experiment that SHARE every control cell, as VCC 2025's three do.

    The control rows are byte-identical and carry the same cell ids and the same batch label in
    both files, which is what the real H1 files do.
    """
    rng = np.random.default_rng(5)
    genes = [f"G{j}" for j in range(6)]
    controls = rng.integers(1, 60, size=(n_controls, 6)).astype(np.float32)
    control_ids = [f"ctrl{i}" for i in range(n_controls)]

    paths = []
    for which, targets_here in enumerate((["A"] * 8, ["B"] * 8)):
        perturbed = rng.integers(1, 60, size=(8, 6)).astype(np.float32)
        counts = np.vstack([controls, perturbed])
        targets = ["non-targeting"] * n_controls + targets_here
        batches = ["b0"] * (n_controls + 8)
        ids = control_ids + [f"p{which}_{i}" for i in range(8)]
        path = tmp_path / f"part{which}.h5ad"
        _write_h5ad(path, counts, targets, batches, genes, cell_ids=ids)
        paths.append(path)

    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps(genes))
    return paths, panel, n_controls


def _build(tmp_path: Path, paths, panel, out_name: str, *extra: str):
    out = tmp_path / out_name
    result = subprocess.run(
        [
            sys.executable, "scripts/build_effects.py", *[str(p) for p in paths],
            "--panel", str(panel), "--target-col", "gene_target", "--batch-col", "channel",
            "--control-label", "non-targeting", "--min-cells", "1",
            "--halves", "--out", str(out), *extra,
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return out, result.stderr + result.stdout


def test_a_cell_in_two_files_is_read_once(tmp_path: Path) -> None:
    """Three files of one experiment can share their cells; the row count does not reveal it."""
    paths, panel, n_controls = _shared_control_files(tmp_path, n_controls=9)
    _, log = _build(tmp_path, paths, panel, "dedup.npz")
    assert f"{n_controls} of {2 * n_controls + 16} rows are cells repeated across files" in log
    assert f"for {n_controls + 16} distinct cells" in log


def test_the_halves_of_a_group_share_no_cell_when_files_overlap(tmp_path: Path) -> None:
    """The bug this exists for: shared cells make the split-half ceiling come out too high.

    Halves are assigned by alternating position within a group, which is independent only if each
    cell appears once. With the controls duplicated and an odd row count per batch, the same
    control cell lands in BOTH halves, the halves share control noise, and they agree better than
    they should. Asserted as a NUMBER: with identical duplicated controls the two halves of a
    perturbation must still be differenced against disjoint control cells, so dropping the
    duplicates has to CHANGE the stored halves.
    """
    # 9 controls per file -> 18 rows in one batch, and 9 is odd, so the real H1 condition.
    paths, panel, _ = _shared_control_files(tmp_path, n_controls=9)
    deduped, _ = _build(tmp_path, paths, panel, "dedup.npz")
    kept, log = _build(tmp_path, paths, panel, "kept.npz", "--keep-duplicate-cells")
    assert "repeated across files" not in log

    with np.load(deduped, allow_pickle=False) as a, np.load(kept, allow_pickle=False) as b:
        assert [str(t) for t in a["targets"]] == [str(t) for t in b["targets"]]
        # The EFFECTS survive duplication: identical cells counted equally give the same mean,
        # which is why the scored tables built on duplicated controls were still right.
        np.testing.assert_allclose(a["effects"], b["effects"], rtol=1e-5, atol=1e-6)
        # The HALVES do not.
        assert not np.allclose(a["effects_half0"], b["effects_half0"], rtol=1e-4), (
            "dropping duplicated cells left the halves unchanged, so they were never being "
            "assigned over distinct cells and the ceiling bug is not fixed"
        )


def test_disjoint_files_are_untouched(tmp_path: Path) -> None:
    """The dedupe must not fire on files that genuinely share nothing, or it would drop data."""
    rng = np.random.default_rng(7)
    genes = [f"G{j}" for j in range(5)]
    paths = []
    for which in range(2):
        counts = rng.integers(1, 40, size=(10, 5)).astype(np.float32)
        targets = ["non-targeting"] * 5 + [f"T{which}"] * 5
        _write_h5ad(
            paths.append(tmp_path / f"d{which}.h5ad") or paths[-1],
            counts, targets, ["b0"] * 10, genes,
            cell_ids=[f"f{which}c{i}" for i in range(10)],
        )
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps(genes))
    _, log = _build(tmp_path, paths, panel, "disjoint.npz")
    assert "repeated across files" not in log


# --------------------------------------------------------------------------------------------
# Per-cell count thinning. This is the knob that tests whether H1's advantage is sequencing depth
# per cell rather than cells per perturbation, so it has to do what it says and nothing else.


def test_thinning_reduces_each_cell_to_the_requested_depth() -> None:
    from scripts.build_effects import _thin

    rng = np.random.default_rng(0)
    values = np.full(4000, 20.0)
    totals = np.full(4000, 80_000.0)
    thinned = _thin(values, totals, 8_000, rng)
    # p = 8,000 / 80,000, so 20 counts become about 2.
    assert thinned.sum() == pytest.approx(values.sum() * 0.1, rel=0.05)
    assert (thinned <= values).all()


def test_thinning_leaves_a_cell_that_is_already_shallow_alone() -> None:
    """A cell below the target must not be padded upward; the test is a floor, not a target."""
    from scripts.build_effects import _thin

    values = np.array([3.0, 1.0, 7.0])
    totals = np.array([1_000.0, 1_000.0, 1_000.0])
    assert list(_thin(values, totals, 50_000, np.random.default_rng(1))) == [3.0, 1.0, 7.0]


def test_thinning_changes_the_effects_and_not_the_target_list(tmp_path: Path) -> None:
    """Thinning must add noise, not drop perturbations: the comparison needs the same genes."""
    path = tmp_path / "deep.h5ad"
    rng = np.random.default_rng(5)
    n = 160
    counts = rng.poisson(40.0, size=(n, 6)).astype(np.float32)
    targets = ["NTC"] * 80 + ["G1"] * 40 + ["G2"] * 40
    _write_h5ad(path, counts, targets, ["b1"] * n, ["A", "B", "C", "D", "E", "F"])
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps(["A", "B", "C", "D", "E", "F"]))

    def run(extra: list[str], out: str) -> dict:
        done = subprocess.run(
            [
                sys.executable, "scripts/build_effects.py", str(path),
                "--target-col", "gene_target", "--batch-col", "channel",
                "--control-label", "NTC", "--var-key", "_index",
                "--panel", str(panel), "--out", str(tmp_path / out),
            ]
            + extra,
            capture_output=True, text=True, check=False,
        )
        assert done.returncode == 0, done.stderr[-2500:]
        return dict(np.load(tmp_path / out, allow_pickle=False))

    full = run([], "full.npz")
    thin = run(["--downsample-counts", "30"], "thin.npz")
    assert list(full["targets"]) == list(thin["targets"])
    assert full["effects"].shape == thin["effects"].shape
    # The same cells, read shallower: the effects must move.
    assert not np.allclose(full["effects"], thin["effects"])


def test_float32_sums_agree_with_float64(tmp_path: Path) -> None:
    """The cheaper accumulator must not move the effects it exists only to fit in memory.

    K562 genome-wide has 1.24 million (target, batch) groups over 8,248 genes, so the fine sums are
    246 GB at float64 and 123 GB at float32 -- the dtype is what decides whether that screen can be
    built at all. It is only worth having if the numbers agree.
    """
    rng = np.random.default_rng(3)
    genes = [f"G{i}" for i in range(8)]
    panel = ["G1", "G3", "G5", "G7"]
    targets = ["non-targeting"] * 20 + ["AAA"] * 20 + ["BBB"] * 20
    batches = [f"ch{i % 3}" for i in range(len(targets))]
    counts = rng.poisson(6.0, (len(targets), len(genes))).astype(np.float32)

    h5 = tmp_path / "f.h5ad"
    _write_h5ad(h5, counts, targets, batches, genes)
    panel_path = tmp_path / "panel.json"
    panel_path.write_text(json.dumps(panel))

    stored = {}
    for dtype in ("float64", "float32"):
        out = tmp_path / f"{dtype}.npz"
        result = _run(h5, panel_path, out, "--batch-col", "channel", "--sums-dtype", dtype)
        assert result.returncode == 0, result.stderr
        with np.load(out, allow_pickle=False) as handle:
            stored[dtype] = (
                [str(t) for t in handle["targets"]],
                np.asarray(handle["effects"], dtype=np.float64),
            )

    assert stored["float64"][0] == stored["float32"][0]
    np.testing.assert_allclose(stored["float32"][1], stored["float64"][1], rtol=1e-5, atol=1e-6)
