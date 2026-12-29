"""The held-out list has to be the same size across lines and measurable on both halves."""

import json

import numpy as np
import pytest

from scripts.held_out_for_line import (
    covered_by_every_layer,
    main,
    perturbations_with_both_halves,
)


def _effects(path, names, *, missing=()):
    rows = np.arange(len(names) * 3, dtype=np.float64).reshape(len(names), 3) + 1.0
    half0, half1 = rows.copy(), rows.copy()
    for name in missing:
        half1[names.index(name)] = 0.0
    np.savez(
        path,
        targets=np.asarray(names),
        genes=np.asarray(["g1", "g2", "g3"]),
        effects=rows,
        effects_half0=half0,
        effects_half1=half1,
    )
    return str(path)


def _layer(path, genes, have):
    np.savez(
        path,
        genes=np.asarray(genes),
        have=np.asarray(have),
        emb=np.zeros((len(genes), 4)),
    )
    return str(path)


def test_a_perturbation_missing_a_half_is_left_out(tmp_path):
    path = _effects(tmp_path / "e.npz", ["A", "B", "C"], missing=["B"])
    assert perturbations_with_both_halves(path) == ["A", "C"]


def test_effects_with_no_halves_stop_the_run(tmp_path):
    path = tmp_path / "f.npz"
    np.savez(path, targets=np.asarray(["A"]), genes=np.asarray(["g1"]), effects=np.ones((1, 1)))
    with pytest.raises(SystemExit, match="no halves"):
        perturbations_with_both_halves(str(path))


def test_only_genes_every_layer_covers_survive(tmp_path):
    one = _layer(tmp_path / "l1.npz", ["A", "B", "C"], [True, True, False])
    two = _layer(tmp_path / "l2.npz", ["A", "B", "C"], [True, False, True])
    assert covered_by_every_layer(["A", "B", "C"], {"one": one, "two": two}) == ["A"]


def test_no_shared_coverage_stops_the_run(tmp_path):
    one = _layer(tmp_path / "l1.npz", ["A"], [True])
    two = _layer(tmp_path / "l2.npz", ["A"], [False])
    with pytest.raises(SystemExit, match="covered by every layer"):
        covered_by_every_layer(["A"], {"one": one, "two": two})


def test_the_list_is_cut_to_the_size_asked_for_and_is_the_same_each_run(tmp_path, monkeypatch):
    names = [f"G{i}" for i in range(50)]
    effects = _effects(tmp_path / "e.npz", names)
    layer = _layer(tmp_path / "l.npz", names, [True] * len(names))
    out = tmp_path / "held.json"

    def run() -> list[str]:
        monkeypatch.setattr(
            "sys.argv",
            ["held_out_for_line.py", effects, "--layers", f"one={layer}", "--size", "12",
             "--out", str(out)],
        )
        assert main() == 0
        return json.loads(out.read_text())["perturbations"]

    first = run()
    assert len(first) == 12
    assert first == sorted(first)
    assert set(first) <= set(names)
    # Deterministic, because a held-out set that moved between runs would make two runs of the same
    # line incomparable without anything in the output saying so.
    assert run() == first


def test_restrict_to_narrows_the_pool_before_sampling(tmp_path, monkeypatch):
    import json

    names = [f"G{i}" for i in range(20)]
    effects = _effects(tmp_path / "e.npz", names)
    layer = _layer(tmp_path / "l.npz", names, [True] * len(names))
    allowed = tmp_path / "allowed.json"
    allowed.write_text(json.dumps({"perturbations": ["G1", "G2", "G3"]}))
    out = tmp_path / "held.json"
    monkeypatch.setattr(
        "sys.argv",
        ["held_out_for_line.py", effects, "--layers", f"one={layer}", "--restrict-to",
         str(allowed), "--size", "240", "--out", str(out)],
    )
    assert main() == 0
    assert json.loads(out.read_text())["perturbations"] == ["G1", "G2", "G3"]


def test_a_restriction_sharing_nothing_stops_the_run(tmp_path, monkeypatch):
    import json

    effects = _effects(tmp_path / "e.npz", ["A"])
    layer = _layer(tmp_path / "l.npz", ["A"], [True])
    allowed = tmp_path / "allowed.json"
    allowed.write_text(json.dumps({"perturbations": ["Z"]}))
    monkeypatch.setattr(
        "sys.argv",
        ["held_out_for_line.py", effects, "--layers", f"one={layer}", "--restrict-to",
         str(allowed), "--out", str(tmp_path / "h.json")],
    )
    with pytest.raises(SystemExit, match="is in"):
        main()
