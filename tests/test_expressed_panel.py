"""Choosing the panel from control cells only.

The point of the script is that the panel must not be able to see a perturbation. These tests
assert exactly that, plus the arithmetic of "detected in at least this fraction", on numbers small
enough to check by hand.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.expressed_panel import detected_in_h5ad


def _write_h5ad(path: Path, matrix: np.ndarray, targets: list[str], genes: list[str]) -> None:
    import anndata as ad
    import pandas as pd

    ad.AnnData(
        X=matrix.astype(np.float32),
        obs=pd.DataFrame({"gene_target": targets}, index=[f"c{i}" for i in range(len(targets))]),
        var=pd.DataFrame(index=pd.Index(genes, name="symbol")),
    ).write_h5ad(path)


def test_only_control_cells_are_counted(tmp_path: Path) -> None:
    """A gene expressed only in perturbed cells must not reach the panel.

    This is the whole reason the panel is chosen here rather than from a variance ranking: a panel
    that can see the perturbed cells is partly chosen for responding to perturbation, and the arms
    are then scored on that same response.
    """
    genes = ["ALWAYS", "ONLY_IN_PERTURBED", "NEVER"]
    matrix = np.array(
        [
            [5.0, 0.0, 0.0],  # control
            [7.0, 0.0, 0.0],  # control
            [1.0, 9.0, 0.0],  # perturbed, and the only cell where ONLY_IN_PERTURBED shows
        ]
    )
    path = tmp_path / "a.h5ad"
    _write_h5ad(path, matrix, ["NTC", "NTC", "G1"], genes)
    found, counts, n_control = detected_in_h5ad(
        str(path), target_col="gene_target", control_label="NTC", var_key="symbol", row_block=10
    )
    assert n_control == 2
    assert dict(zip(found, counts, strict=True)) == {
        "ALWAYS": 2,
        "ONLY_IN_PERTURBED": 0,
        "NEVER": 0,
    }


def test_detection_counts_cells_not_magnitude(tmp_path: Path) -> None:
    """One big value in one cell is not an expressed gene; a small value in many cells is."""
    genes = ["BROAD", "SPIKE"]
    matrix = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 999.0]])
    path = tmp_path / "b.h5ad"
    _write_h5ad(path, matrix, ["NTC"] * 4, genes)
    found, counts, n_control = detected_in_h5ad(
        str(path), target_col="gene_target", control_label="NTC", var_key="symbol", row_block=10
    )
    assert dict(zip(found, counts, strict=True)) == {"BROAD": 3, "SPIKE": 1}


def test_a_line_with_no_controls_stops_rather_than_choosing_from_nothing(tmp_path: Path) -> None:
    path = tmp_path / "c.h5ad"
    _write_h5ad(path, np.ones((2, 2)), ["G1", "G2"], ["A", "B"])
    with pytest.raises(SystemExit, match="no cell"):
        detected_in_h5ad(
            str(path), target_col="gene_target", control_label="NTC", var_key="symbol",
            row_block=10,
        )


def test_the_threshold_and_the_cells_behind_it_are_recorded(tmp_path: Path) -> None:
    """A panel that does not say how it was chosen cannot be compared with another one."""
    genes = ["A", "B", "C"]
    matrix = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    path = tmp_path / "d.h5ad"
    _write_h5ad(path, matrix, ["NTC"] * 4, genes)
    out = tmp_path / "panel.json"
    done = subprocess.run(
        [
            sys.executable, "scripts/expressed_panel.py", "--h5ad", str(path),
            "--control-label", "NTC", "--var-key", "symbol",
            "--min-fraction", "0.5", "--out", str(out),
        ],
        capture_output=True, text=True, check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    stored = json.loads(out.read_text())
    # B is in 1 of 4 control cells, so it fails a 50% threshold; C is in none.
    assert stored["genes"] == ["A"]
    assert stored["min_fraction"] == 0.5
    assert stored["control_cells"] == 4
    assert stored["selected_from"] == "control cells only"


def test_a_threshold_no_gene_reaches_stops_with_the_best_one(tmp_path: Path) -> None:
    path = tmp_path / "e.h5ad"
    _write_h5ad(path, np.array([[1.0, 0.0], [0.0, 0.0]]), ["NTC", "NTC"], ["A", "B"])
    out = tmp_path / "panel.json"
    done = subprocess.run(
        [
            sys.executable, "scripts/expressed_panel.py", "--h5ad", str(path),
            "--control-label", "NTC", "--var-key", "symbol",
            "--min-fraction", "0.9", "--out", str(out),
        ],
        capture_output=True, text=True, check=False,
    )
    assert done.returncode != 0
    assert "50.0%" in done.stderr or "50.0%" in done.stdout
    assert not out.exists()
