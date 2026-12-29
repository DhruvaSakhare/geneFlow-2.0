"""Concatenating knowledge layers: coverage, scale, and whether a wide layer wins on width.

The combined-vs-single comparison is only meaningful if the combination is not handed an
advantage the single layers do not have. Two ways it could be: by covering an easier set of
genes, and by bringing more columns. Both are asserted here.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def _layer(path: Path, genes: list[str], dims: int, seed: int, have: list[bool] | None = None):
    rng = np.random.default_rng(seed)
    np.savez_compressed(
        path,
        genes=np.asarray(genes),
        emb=(rng.normal(size=(len(genes), dims)) * 30.0).astype(np.float32),
        have=np.asarray(have if have is not None else [True] * len(genes)),
    )
    return path


def _combine(tmp_path: Path, *args: str, out_name: str = "c.npz") -> Path:
    out = tmp_path / out_name
    result = subprocess.run(
        [sys.executable, "scripts/combine_layers.py", *args, "--out", str(out)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-2500:]
    return out


def test_a_gene_is_kept_only_when_every_layer_covers_it(tmp_path: Path) -> None:
    """Zero-filling the missing part would hand the model a value where there is an absence."""
    genes = [f"G{i}" for i in range(6)]
    a = _layer(tmp_path / "a.npz", genes, 4, 0, have=[True] * 6)
    b = _layer(tmp_path / "b.npz", genes, 5, 1, have=[True, True, False, True, False, True])

    out = _combine(tmp_path, "--layers", f"a={a}", f"b={b}")
    with np.load(out, allow_pickle=False) as handle:
        assert sorted(str(g) for g in handle["genes"]) == ["G0", "G1", "G3", "G5"]
        assert handle["have"].all()
        assert handle["emb"].shape == (4, 9)


def test_each_layer_is_standardised_so_one_scale_cannot_dominate(tmp_path: Path) -> None:
    genes = [f"G{i}" for i in range(40)]
    a = _layer(tmp_path / "a.npz", genes, 4, 2)
    big = tmp_path / "big.npz"
    rng = np.random.default_rng(3)
    np.savez_compressed(
        big,
        genes=np.asarray(genes),
        emb=(rng.normal(size=(40, 4)) * 10_000.0).astype(np.float32),
        have=np.ones(40, dtype=bool),
    )
    out = _combine(tmp_path, "--layers", f"a={a}", f"big={big}")
    with np.load(out, allow_pickle=False) as handle:
        emb = handle["emb"]
    # Every column on the same footing, whatever it arrived as.
    np.testing.assert_allclose(emb.std(axis=0), np.ones(8), rtol=0.05)


def test_raw_concatenation_leaves_the_scales_apart(tmp_path: Path) -> None:
    """The opposite of the above, so the flag is shown to do something rather than be described."""
    genes = [f"G{i}" for i in range(40)]
    a = _layer(tmp_path / "a.npz", genes, 3, 4)
    out = _combine(tmp_path, "--layers", f"a={a}", "--no-standardise", out_name="raw.npz")
    with np.load(out, allow_pickle=False) as handle:
        assert handle["emb"].std() > 5.0


def test_equalising_blocks_gives_each_layer_the_same_total_variance(tmp_path: Path) -> None:
    """Standardising equalises COLUMNS; a 64-wide layer beside a 960-wide one is still outvoted.

    Without the flag the wide block supplies variance in proportion to its width, so a combined
    arm could beat a single one on width alone. With it, each block's columns sum to one.
    """
    genes = [f"G{i}" for i in range(60)]
    narrow = _layer(tmp_path / "n.npz", genes, 4, 5)
    wide = _layer(tmp_path / "w.npz", genes, 36, 6)

    plain = _combine(tmp_path, "--layers", f"n={narrow}", f"w={wide}", out_name="p.npz")
    with np.load(plain, allow_pickle=False) as handle:
        emb = handle["emb"]
    assert np.isclose(emb[:, :4].var(axis=0).sum() * 9, emb[:, 4:].var(axis=0).sum(), rtol=0.15)

    equal = _combine(
        tmp_path, "--layers", f"n={narrow}", f"w={wide}", "--equalise-blocks", out_name="e.npz"
    )
    with np.load(equal, allow_pickle=False) as handle:
        emb = handle["emb"]
    np.testing.assert_allclose(emb[:, :4].var(axis=0).sum(), emb[:, 4:].var(axis=0).sum(), rtol=0.1)


def test_the_metadata_records_how_it_was_built(tmp_path: Path) -> None:
    """A combined file is read back weeks later; how it was scaled must not need the command."""
    genes = [f"G{i}" for i in range(20)]
    a = _layer(tmp_path / "a.npz", genes, 3, 7)
    b = _layer(tmp_path / "b.npz", genes, 5, 8)
    out = _combine(tmp_path, "--layers", f"a={a}", f"b={b}", "--equalise-blocks")
    with np.load(out, allow_pickle=False) as handle:
        meta = json.loads(str(handle["meta"]))
    assert meta["layers"] == {"a": 3, "b": 5}
    assert meta["standardised"] is True
    assert meta["equalised_blocks"] is True


def test_layers_sharing_no_gene_stop_rather_than_write_an_empty_file(tmp_path: Path) -> None:
    a = _layer(tmp_path / "a.npz", ["A", "B"], 3, 9)
    b = _layer(tmp_path / "b.npz", ["C", "D"], 3, 10)
    result = subprocess.run(
        [
            sys.executable, "scripts/combine_layers.py",
            "--layers", f"a={a}", f"b={b}", "--out", str(tmp_path / "x.npz"),
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert "share no gene" in result.stderr


# ------------------------------------------------------------------- the matrix driver


def test_the_matrix_scores_every_subset_on_one_panel(tmp_path: Path) -> None:
    """Single against combined is only a comparison if both answer the same question.

    A combined layer covers the intersection of its parts, so scored on its own coverage each
    configuration would face a different set of genes. The panel is fixed to the genes every
    layer covers and every configuration, singles included, is scored on exactly that.
    """
    rng = np.random.default_rng(12)
    n, width = 60, 10
    targets = [f"T{i}" for i in range(n)]
    effects_path = tmp_path / "e.npz"
    np.savez_compressed(
        effects_path,
        effects=rng.normal(size=(n, 8)).astype(np.float32),
        targets=np.asarray(targets),
        genes=np.asarray([f"G{j}" for j in range(8)]),
        n_cells=np.full(n, 400),
    )
    # Each layer misses a different slice, so the panel is strictly smaller than any one layer's.
    a = _layer(tmp_path / "a.npz", targets, width, 1, have=[i % 7 != 0 for i in range(n)])
    b = _layer(tmp_path / "b.npz", targets, width, 2, have=[i % 11 != 0 for i in range(n)])
    held = tmp_path / "h.json"
    held.write_text(json.dumps({"perturbations": targets[:20]}))

    out_dir = tmp_path / "run"
    result = subprocess.run(
        [
            sys.executable, "scripts/layer_matrix.py", str(effects_path),
            "--target-genes", str(held), "--layer", f"a={a}", "--layer", f"b={b}",
            "--kinds", "mean_effect", "linear", "--folds", "2", "--out-dir", str(out_dir),
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    scored = json.loads((out_dir / "results.json").read_text())["results"]
    assert sorted(scored) == ["a", "a+b", "b"]

    panel = json.loads((out_dir / "panel.json").read_text())["genes"]
    # Every configuration covered every gene it was scored on -- no silent fallbacks.
    for config in scored.values():
        assert config["_coverage"]["held_out_covered"] == len(panel)
        assert config["_coverage"]["held_out_total"] == len(panel)


def test_matched_width_gives_every_block_the_same_column_count(tmp_path: Path) -> None:
    """Equalising variance is not enough; a wide block of noise still eats the penalty budget.

    On synthetic data where two of four layers carried signal, the native-width combination
    scored WORSE than the best single layer for that reason alone, which is why matched width is
    the primary table.
    """
    rng = np.random.default_rng(13)
    n = 50
    targets = [f"T{i}" for i in range(n)]
    effects_path = tmp_path / "e.npz"
    np.savez_compressed(
        effects_path,
        effects=rng.normal(size=(n, 6)).astype(np.float32),
        targets=np.asarray(targets),
        genes=np.asarray([f"G{j}" for j in range(6)]),
        n_cells=np.full(n, 400),
    )
    narrow = _layer(tmp_path / "n.npz", targets, 8, 3)
    wide = _layer(tmp_path / "w.npz", targets, 40, 4)
    held = tmp_path / "h.json"
    held.write_text(json.dumps(targets[:15]))

    out_dir = tmp_path / "run"
    result = subprocess.run(
        [
            sys.executable, "scripts/layer_matrix.py", str(effects_path),
            "--target-genes", str(held), "--layer", f"n={narrow}", "--layer", f"w={wide}",
            "--match-width", "8", "--kinds", "mean_effect", "--folds", "1",
            "--out-dir", str(out_dir),
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    scored = json.loads((out_dir / "results.json").read_text())["results"]
    assert scored["n"]["_coverage"]["dims"] == 8
    assert scored["w"]["_coverage"]["dims"] == 8, "the wide layer was not reduced"
    assert scored["n+w"]["_coverage"]["dims"] == 16


def test_a_missing_layer_stops_the_matrix_rather_than_being_dropped(tmp_path: Path) -> None:
    """A table missing a layer looks exactly like a table where that layer lost."""
    rng = np.random.default_rng(14)
    targets = [f"T{i}" for i in range(20)]
    effects_path = tmp_path / "e.npz"
    np.savez_compressed(
        effects_path,
        effects=rng.normal(size=(20, 4)).astype(np.float32),
        targets=np.asarray(targets),
        genes=np.asarray([f"G{j}" for j in range(4)]),
    )
    a = _layer(tmp_path / "a.npz", targets, 5, 15)
    held = tmp_path / "h.json"
    held.write_text(json.dumps(targets[:5]))

    result = subprocess.run(
        [
            sys.executable, "scripts/layer_matrix.py", str(effects_path),
            "--target-genes", str(held), "--layer", f"a={a}",
            "--layer", f"gone={tmp_path / 'nope.npz'}", "--out-dir", str(tmp_path / "r"),
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert "is not at" in result.stderr
