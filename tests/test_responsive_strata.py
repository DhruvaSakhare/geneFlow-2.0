"""Stratifying by responsiveness must record how the stratum was chosen, or it reads as a result.

Choosing the test set by the quantity being predicted lifts every arm and the ceiling at once and
nothing in a results file says so, which is the same shape as the leaks this project has already
had to retract. So the selection source and its standing are written into every stratum file.
"""

import json

import numpy as np
import pytest

from scripts.responsive_strata import STANDING, magnitudes


def _effects(path, names, norms, *, half_norms=None):
    rows = np.zeros((len(names), 2))
    rows[:, 0] = norms
    halves = np.zeros((len(names), 2))
    halves[:, 0] = half_norms if half_norms is not None else norms
    np.savez(
        path,
        targets=np.asarray(names),
        genes=np.asarray(["g1", "g2"]),
        effects=rows,
        effects_half0=halves,
        effects_half1=halves,
    )
    return str(path)


def _run(argv, monkeypatch):
    from scripts.responsive_strata import main

    monkeypatch.setattr("sys.argv", ["responsive_strata.py", *argv])
    return main()


def test_the_responsive_half_is_the_larger_half_and_says_how_it_was_chosen(tmp_path, monkeypatch):
    names = [f"G{i}" for i in range(10)]
    effects = _effects(tmp_path / "e.npz", names, norms=list(range(1, 11)))
    held = tmp_path / "held.json"
    held.write_text(json.dumps({"perturbations": names}))
    assert (
        _run(
            [effects, "--source", "own", "--targets", str(held), "--fraction", "0.5",
             "--out-prefix", str(tmp_path / "s")],
            monkeypatch,
        )
        == 0
    )
    top = json.loads((tmp_path / "s_responsive.json").read_text())
    bottom = json.loads((tmp_path / "s_unresponsive.json").read_text())
    assert top["perturbations"] == ["G5", "G6", "G7", "G8", "G9"]
    assert bottom["perturbations"] == ["G0", "G1", "G2", "G3", "G4"]
    assert top["median_magnitude"] > bottom["median_magnitude"]
    # The standing of the selection travels with the file, so a table built from it cannot quietly
    # present a leaky stratum as a clean one.
    assert top["selected_by"] == "own"
    assert "LEAKS" in top["selection_standing"]


def test_another_line_can_supply_the_ranking(tmp_path, monkeypatch):
    names = [f"G{i}" for i in range(6)]
    here = _effects(tmp_path / "here.npz", names, norms=[1, 1, 1, 1, 1, 1])
    there = _effects(tmp_path / "there.npz", names, norms=[9, 8, 7, 1, 1, 1])
    held = tmp_path / "held.json"
    held.write_text(json.dumps({"perturbations": names}))
    _run(
        [here, "--source", "line", "--from-effects", there, "--targets", str(held),
         "--fraction", "0.5", "--out-prefix", str(tmp_path / "s")],
        monkeypatch,
    )
    top = json.loads((tmp_path / "s_responsive.json").read_text())
    assert top["perturbations"] == ["G0", "G1", "G2"]
    assert top["selected_by"] == "line"
    assert "no leak" in top["selection_standing"]


def test_the_half_source_reads_the_half_and_not_the_whole(tmp_path, monkeypatch):
    names = ["A", "B"]
    # The whole effect ranks A first; the half ranks B first, so the files must differ by source.
    path = _effects(tmp_path / "e.npz", names, norms=[9.0, 1.0], half_norms=[1.0, 9.0])
    held = tmp_path / "held.json"
    held.write_text(json.dumps({"perturbations": names}))
    _run(
        [path, "--source", "half", "--targets", str(held), "--fraction", "0.5",
         "--out-prefix", str(tmp_path / "h")],
        monkeypatch,
    )
    assert json.loads((tmp_path / "h_responsive.json").read_text())["perturbations"] == ["B"]
    assert magnitudes(path, key="effects")["A"] == 9.0


def test_a_line_sharing_no_targets_stops_rather_than_writing_an_empty_stratum(
    tmp_path, monkeypatch
):
    here = _effects(tmp_path / "here.npz", ["A"], norms=[1.0])
    there = _effects(tmp_path / "there.npz", ["Z"], norms=[5.0])
    held = tmp_path / "held.json"
    held.write_text(json.dumps({"perturbations": ["A"]}))
    with pytest.raises(SystemExit, match="share no targets"):
        _run(
            [here, "--source", "line", "--from-effects", there, "--targets", str(held),
             "--out-prefix", str(tmp_path / "x")],
            monkeypatch,
        )


def test_every_source_declares_a_standing():
    assert set(STANDING) == {"own", "half", "line"}
    assert all(text for text in STANDING.values())
