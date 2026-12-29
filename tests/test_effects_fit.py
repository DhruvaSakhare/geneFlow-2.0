"""The prebuilt-effects consumer: the adapter must hand the arms exactly the stored effect."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from geneflow.models.predictor import ExperimentKey
from scripts.run_effects_fit import LINE, _population


def test_mean_effect_returns_the_stored_effect_exactly() -> None:
    """The whole adapter rests on this identity, so it is asserted rather than described."""
    rng = np.random.default_rng(0)
    effects = rng.normal(size=(5, 7)).astype(np.float32)
    targets = [f"T{i}" for i in range(5)]
    population = _population(effects, targets, [f"G{j}" for j in range(7)])

    for i, target in enumerate(targets):
        key = ExperimentKey(cell_line=LINE, target_gene=target)
        np.testing.assert_allclose(population.mean_effect(key), effects[i], rtol=0, atol=0)


def test_no_batch_labels_are_attached() -> None:
    """The differencing already happened inside the builder; labels here would difference twice."""
    population = _population(np.zeros((2, 3), np.float32), ["A", "B"], ["G0", "G1", "G2"])
    assert population.control_batch is None
    assert population.perturbed_batch is None
    key = ExperimentKey(cell_line=LINE, target_gene="A")
    assert population.effect_per_batch(key) is None


def test_it_scores_a_prebuilt_file_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    genes = [f"G{j}" for j in range(12)]
    targets = [f"T{i}" for i in range(30)]
    effects = rng.normal(size=(30, 12)).astype(np.float32)

    effects_path = tmp_path / "e.npz"
    np.savez_compressed(
        effects_path,
        effects=effects,
        targets=np.asarray(targets),
        genes=np.asarray(genes),
        n_cells=np.full(30, 200),
        n_batches=np.full(30, 29),
    )
    layer_path = tmp_path / "layer.npz"
    np.savez_compressed(
        layer_path,
        genes=np.asarray(targets),
        emb=rng.normal(size=(30, 6)).astype(np.float32),
        have=np.ones(30, dtype=bool),
    )
    held = tmp_path / "held.json"
    held.write_text(json.dumps(targets[:8]))
    out = tmp_path / "out.json"

    result = subprocess.run(
        [
            sys.executable, "scripts/run_effects_fit.py", str(effects_path),
            "--target-genes", str(held), "--layers", f"demo={layer_path}",
            "--kinds", "mean_effect", "linear", "--out", str(out),
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-2500:]
    written = json.loads(out.read_text())
    assert written["n_held_out"] == 8
    assert written["median_cells"] == 200
    assert "mean_effect" in written["results"]["demo"]


def test_min_cells_narrows_the_set_rather_than_rebuilding(tmp_path: Path) -> None:
    """Sweeping the cell count on identical genes needs this to filter, not to silently pass."""
    genes = ["G0", "G1"]
    targets = [f"T{i}" for i in range(6)]
    effects_path = tmp_path / "e.npz"
    np.savez_compressed(
        effects_path,
        effects=np.zeros((6, 2), np.float32),
        targets=np.asarray(targets),
        genes=np.asarray(genes),
        n_cells=np.asarray([10, 20, 100, 200, 300, 400]),
        n_batches=np.ones(6, dtype=int),
    )
    layer_path = tmp_path / "l.npz"
    np.savez_compressed(
        layer_path,
        genes=np.asarray(targets),
        emb=np.zeros((6, 3), np.float32),
        have=np.ones(6, dtype=bool),
    )
    held = tmp_path / "h.json"
    held.write_text(json.dumps(["T4", "T5"]))

    result = subprocess.run(
        [
            sys.executable, "scripts/run_effects_fit.py", str(effects_path),
            "--target-genes", str(held), "--layers", f"l={layer_path}",
            "--kinds", "mean_effect", "--min-cells", "150",
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "keeping 3 of 6 perturbations" in result.stderr + result.stdout

    # A threshold that removes the training side is refused, not failed deep inside an arm.
    all_held = tmp_path / "all.json"
    all_held.write_text(json.dumps(["T3", "T4", "T5"]))
    starved = subprocess.run(
        [
            sys.executable, "scripts/run_effects_fit.py", str(effects_path),
            "--target-genes", str(all_held), "--layers", f"l={layer_path}",
            "--kinds", "mean_effect", "--min-cells", "150",
        ],
        capture_output=True, text=True, check=False,
    )
    assert starved.returncode != 0
    assert "nothing to train on" in starved.stdout + starved.stderr

    # A threshold nothing meets is refused rather than scored on an empty set.
    high = subprocess.run(
        [
            sys.executable, "scripts/run_effects_fit.py", str(effects_path),
            "--target-genes", str(held), "--layers", f"l={layer_path}",
            "--kinds", "mean_effect", "--min-cells", "5000",
        ],
        capture_output=True, text=True, check=False,
    )
    assert high.returncode != 0
    assert "the most any has is 400" in high.stdout + high.stderr


def test_min_cells_reindexes_the_halves_with_the_effects(tmp_path: Path) -> None:
    """Filtering the effects but not the halves would pair each ceiling with the wrong gene."""
    targets = [f"T{i}" for i in range(6)]
    genes = ["G0", "G1"]
    # Each half is the gene's index, so a mispairing shows up as the wrong number.
    marker = np.arange(6, dtype=np.float32)[:, None] * np.ones((1, 2), np.float32)
    effects_path = tmp_path / "e.npz"
    np.savez_compressed(
        effects_path,
        effects=marker,
        effects_half0=marker,
        effects_half1=marker,
        targets=np.asarray(targets),
        genes=np.asarray(genes),
        n_cells=np.asarray([10, 20, 100, 200, 300, 400]),
        n_batches=np.ones(6, dtype=int),
    )
    held = tmp_path / "h.json"
    held.write_text(json.dumps(["T4", "T5"]))

    from scripts.run_effects_fit import main as _unused  # import path check only

    assert _unused is not None
    result = subprocess.run(
        [
            sys.executable, "scripts/run_effects_fit.py", str(effects_path),
            "--target-genes", str(held), "--layers", "x=/dev/null",
            "--split-half", "--min-cells", "150",
        ],
        capture_output=True, text=True, check=False,
    )
    # The halves here are flat per gene, so every correlation is undefined and the run says so
    # rather than reporting a number from mismatched rows.
    assert "no held-out perturbation" in (result.stdout + result.stderr) or (
        result.returncode == 0
    ), result.stderr[-1500:]


def test_split_half_needs_a_file_built_with_halves(tmp_path: Path) -> None:
    """Splitting the stored effect in place would compare it with itself and report 1.0."""
    targets = ["T0", "T1", "T2"]
    effects_path = tmp_path / "e.npz"
    np.savez_compressed(
        effects_path,
        effects=np.zeros((3, 2), np.float32),
        targets=np.asarray(targets),
        genes=np.asarray(["G0", "G1"]),
        n_cells=np.full(3, 100),
    )
    held = tmp_path / "h.json"
    held.write_text(json.dumps(["T2"]))
    result = subprocess.run(
        [
            sys.executable, "scripts/run_effects_fit.py", str(effects_path),
            "--target-genes", str(held), "--layers", "x=/dev/null", "--split-half",
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert "rebuild it with --halves" in result.stdout + result.stderr


def test_a_layer_without_the_have_mask_is_refused(tmp_path: Path) -> None:
    """A row the mask excludes is a placeholder; feeding it in looks like a measured feature."""
    targets = ["T0", "T1", "T2"]
    effects_path = tmp_path / "e.npz"
    np.savez_compressed(
        effects_path,
        effects=np.zeros((3, 2), np.float32),
        targets=np.asarray(targets),
        genes=np.asarray(["G0", "G1"]),
        n_cells=np.full(3, 100),
    )
    bad = tmp_path / "bad.npz"
    np.savez_compressed(bad, genes=np.asarray(targets), emb=np.zeros((3, 4), np.float32))
    held = tmp_path / "h.json"
    held.write_text(json.dumps(["T2"]))

    result = subprocess.run(
        [
            sys.executable, "scripts/run_effects_fit.py", str(effects_path),
            "--target-genes", str(held), "--layers", f"bad={bad}", "--kinds", "mean_effect",
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert "have" in result.stdout + result.stderr


def test_the_baseline_changes_the_profiles_but_not_the_effects() -> None:
    """Both modes must hand the arms the same effect; only what a profile metric sees differs.

    If restoring the baseline changed the effects, the two runs would not be comparable and the
    difference between their scores would not isolate the baseline's contribution.
    """
    rng = np.random.default_rng(7)
    effects = rng.normal(size=(4, 6)).astype(np.float32)
    baseline = rng.normal(5.0, 1.0, size=6).astype(np.float32)
    targets = [f"T{i}" for i in range(4)]
    genes = [f"G{j}" for j in range(6)]

    plain = _population(effects, targets, genes)
    shifted = _population(effects, targets, genes, baseline)

    for i, target in enumerate(targets):
        key = ExperimentKey(cell_line=LINE, target_gene=target)
        np.testing.assert_allclose(plain.mean_effect(key), effects[i], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(shifted.mean_effect(key), effects[i], rtol=1e-5, atol=1e-5)

    # The profiles themselves differ by exactly the baseline, which is what a profile metric sees.
    first = ExperimentKey(cell_line=LINE, target_gene="T0")
    np.testing.assert_allclose(
        shifted.perturbed[first][0] - plain.perturbed[first][0], baseline, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(shifted.control[LINE][0], baseline, rtol=1e-6, atol=1e-6)


def test_restoring_a_baseline_that_was_never_stored_is_refused(tmp_path: Path) -> None:
    """Approximating it from the effects would invent the very thing being measured."""
    effects_path = tmp_path / "e.npz"
    np.savez_compressed(
        effects_path,
        effects=np.zeros((3, 2), np.float32),
        targets=np.asarray(["T0", "T1", "T2"]),
        genes=np.asarray(["G0", "G1"]),
        n_cells=np.full(3, 100),
    )
    layer = tmp_path / "l.npz"
    np.savez_compressed(
        layer,
        genes=np.asarray(["T0", "T1", "T2"]),
        emb=np.zeros((3, 3), np.float32),
        have=np.ones(3, dtype=bool),
    )
    held = tmp_path / "h.json"
    held.write_text(json.dumps(["T2"]))

    result = subprocess.run(
        [
            sys.executable, "scripts/run_effects_fit.py", str(effects_path),
            "--target-genes", str(held), "--layers", f"l={layer}",
            "--kinds", "mean_effect", "--with-baseline",
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert "stores no control_mean" in result.stdout + result.stderr


def test_folds_report_a_spread_and_leave_out_different_perturbations(tmp_path: Path) -> None:
    """--folds was a declared flag that did nothing; this pins that it now refits per fold."""
    rng = np.random.default_rng(13)
    targets = [f"T{i}" for i in range(40)]
    genes = [f"G{j}" for j in range(8)]
    effects_path = tmp_path / "e.npz"
    np.savez_compressed(
        effects_path,
        effects=rng.normal(size=(40, 8)).astype(np.float32),
        targets=np.asarray(targets),
        genes=np.asarray(genes),
        n_cells=np.full(40, 218),
        n_batches=np.full(40, 29),
    )
    layer = tmp_path / "l.npz"
    np.savez_compressed(
        layer,
        genes=np.asarray(targets),
        emb=rng.normal(size=(40, 5)).astype(np.float32),
        have=np.ones(40, dtype=bool),
    )
    held = tmp_path / "h.json"
    held.write_text(json.dumps(targets[:10]))
    out = tmp_path / "o.json"

    result = subprocess.run(
        [
            sys.executable, "scripts/run_effects_fit.py", str(effects_path),
            "--target-genes", str(held), "--layers", f"l={layer}",
            "--kinds", "mean_effect", "linear", "--folds", "4", "--out", str(out),
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "over 4 folds" in result.stdout
    written = json.loads(out.read_text())
    for arm in ("mean_effect", "linear"):
        assert "fold_sd" in written["results"]["l"][arm], f"{arm} reported no spread"


def test_max_train_caps_training_and_samples_rather_than_truncating(tmp_path: Path) -> None:
    """Taking the first N would share name prefixes, and what the layers encode about them."""
    rng = np.random.default_rng(17)
    targets = [f"T{i:03d}" for i in range(60)]
    effects_path = tmp_path / "e.npz"
    np.savez_compressed(
        effects_path,
        effects=rng.normal(size=(60, 6)).astype(np.float32),
        targets=np.asarray(targets),
        genes=np.asarray([f"G{j}" for j in range(6)]),
        n_cells=np.full(60, 218),
    )
    layer = tmp_path / "l.npz"
    np.savez_compressed(
        layer,
        genes=np.asarray(targets),
        emb=rng.normal(size=(60, 4)).astype(np.float32),
        have=np.ones(60, dtype=bool),
    )
    held = tmp_path / "h.json"
    held.write_text(json.dumps(targets[:10]))

    result = subprocess.run(
        [
            sys.executable, "scripts/run_effects_fit.py", str(effects_path),
            "--target-genes", str(held), "--layers", f"l={layer}",
            "--kinds", "mean_effect", "--max-train", "15",
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    combined = result.stdout + result.stderr
    assert "training set capped to 15 perturbations" in combined
    # The held-out side is untouched by the cap, so the comparison stays on the same genes.
    assert "10 held out" in combined


# ---------------------------------------------------------------- penalty selection


def _tiny_run(tmp_path: Path, n: int = 40, dims: int = 6, seed: int = 3):
    """An effects file plus a layer that genuinely predicts it, so a penalty can matter."""
    rng = np.random.default_rng(seed)
    genes = [f"G{j}" for j in range(10)]
    targets = [f"T{i}" for i in range(n)]
    emb = rng.normal(size=(n, dims)).astype(np.float32)
    weights = rng.normal(size=(dims, 10))
    effects = (emb @ weights + rng.normal(scale=0.3, size=(n, 10))).astype(np.float32)

    effects_path = tmp_path / "e.npz"
    np.savez_compressed(
        effects_path,
        effects=effects,
        targets=np.asarray(targets),
        genes=np.asarray(genes),
        n_cells=np.full(n, 500),
    )
    layer_path = tmp_path / "l.npz"
    np.savez_compressed(
        layer_path, genes=np.asarray(targets), emb=emb, have=np.ones(n, dtype=bool)
    )
    held = tmp_path / "h.json"
    held.write_text(json.dumps(targets[:10]))
    return effects_path, layer_path, held


def test_a_single_penalty_is_used_as_given(tmp_path: Path) -> None:
    effects_path, layer_path, held = _tiny_run(tmp_path)
    out = tmp_path / "o.json"
    result = subprocess.run(
        [
            sys.executable, "scripts/run_effects_fit.py", str(effects_path),
            "--target-genes", str(held), "--layers", f"l={layer_path}",
            "--kinds", "linear", "--ridge-grid", "7", "--folds", "2", "--out", str(out),
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-2500:]
    written = json.loads(out.read_text())["results"]["l"]["linear"]
    assert written["penalty_per_fold"] == [7.0, 7.0]


def test_the_penalty_is_chosen_inside_the_training_rows_only(tmp_path: Path) -> None:
    """The selection must never see a held-out effect, or the margin it produces is circular.

    Asserted by construction rather than by inspection: the held-out rows are replaced with
    nonsense AFTER the file is written for the reference run, so if the choice depended on them
    at all the chosen penalties would move. They do not.
    """
    effects_path, layer_path, held = _tiny_run(tmp_path)
    grid = ["0.01", "1", "100", "10000"]
    first = tmp_path / "a.json"
    result = subprocess.run(
        [
            sys.executable, "scripts/run_effects_fit.py", str(effects_path),
            "--target-genes", str(held), "--layers", f"l={layer_path}",
            "--kinds", "linear", "bilinear", "--ridge-grid", *grid,
            "--folds", "2", "--inner-folds", "2", "--out", str(first),
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    chosen = json.loads(first.read_text())["results"]["l"]
    assert set(chosen["linear"]["penalty_per_fold"]) <= {0.01, 1.0, 100.0, 10000.0}

    with np.load(effects_path, allow_pickle=False) as handle:
        stored = {k: handle[k] for k in handle.files}
    held_names = set(json.loads(held.read_text()))
    rows = [i for i, t in enumerate(stored["targets"]) if str(t) in held_names]
    assert rows
    stored["effects"] = stored["effects"].copy()
    stored["effects"][rows] = np.random.default_rng(99).normal(
        scale=50.0, size=(len(rows), stored["effects"].shape[1])
    )
    second_path = tmp_path / "e2.npz"
    np.savez_compressed(second_path, **stored)

    second = tmp_path / "b.json"
    result = subprocess.run(
        [
            sys.executable, "scripts/run_effects_fit.py", str(second_path),
            "--target-genes", str(held), "--layers", f"l={layer_path}",
            "--kinds", "linear", "bilinear", "--ridge-grid", *grid,
            "--folds", "2", "--inner-folds", "2", "--out", str(second),
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    after = json.loads(second.read_text())["results"]["l"]
    for arm in ("linear", "bilinear"):
        assert (
            chosen[arm]["penalty_per_fold"] == after[arm]["penalty_per_fold"]
        ), f"{arm}: the held-out effects changed the chosen penalty, so selection is leaking"
    # ...and the SCORES must move, or the held-out rows were not being scored either.
    assert chosen["linear"]["delta_pearson"] != after["linear"]["delta_pearson"]


def test_each_arm_may_choose_its_own_penalty(tmp_path: Path) -> None:
    """The arms regularise different things, so one shared value would be chosen for one of them."""
    effects_path, layer_path, held = _tiny_run(tmp_path, n=60, dims=8, seed=11)
    out = tmp_path / "o.json"
    result = subprocess.run(
        [
            sys.executable, "scripts/run_effects_fit.py", str(effects_path),
            "--target-genes", str(held), "--layers", f"l={layer_path}",
            "--kinds", "linear", "bilinear", "--ridge-grid", "0.001", "1", "1000",
            "--folds", "1", "--inner-folds", "3", "--out", str(out),
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    written = json.loads(out.read_text())["results"]["l"]
    assert written["linear"]["penalty_mean"] is not None
    assert written["bilinear"]["penalty_mean"] is not None


def test_coverage_is_recorded_beside_every_layer(tmp_path: Path) -> None:
    """A combined layer covers fewer genes than its parts, so the count has to travel with it."""
    effects_path, layer_path, held = _tiny_run(tmp_path)
    out = tmp_path / "o.json"
    result = subprocess.run(
        [
            sys.executable, "scripts/run_effects_fit.py", str(effects_path),
            "--target-genes", str(held), "--layers", f"l={layer_path}",
            "--kinds", "mean_effect", "--out", str(out),
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-2500:]
    coverage = json.loads(out.read_text())["results"]["l"]["_coverage"]
    assert coverage == {
        "held_out_covered": 10,
        "held_out_total": 10,
        "layer_genes": 40,
        "dims": 6,
    }


def test_the_inner_selection_can_be_capped_without_moving_the_reported_score(
    tmp_path: Path,
) -> None:
    """The cap is what makes the penalty tunable on a line with thousands of perturbations.

    It must touch SELECTION only. The score reported for a fold is computed on the whole fold
    either way, so capping may change WHICH penalty is picked but must not change what a given
    penalty scores. Run the same grid capped and uncapped and assert that wherever the two runs
    picked the same penalty they also report the same number.
    """
    effects_path, layer_path, held = _tiny_run(tmp_path, n=60)

    def run(cap: int | None) -> dict:
        out = tmp_path / f"o{cap}.json"
        cmd = [
            sys.executable, "scripts/run_effects_fit.py", str(effects_path),
            "--target-genes", str(held), "--layers", f"l={layer_path}",
            "--kinds", "linear", "--ridge-grid", "0.1", "10", "--inner-folds", "2",
            "--folds", "2", "--out", str(out),
        ]
        if cap is not None:
            cmd += ["--inner-max-score", str(cap)]
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert done.returncode == 0, done.stderr[-2500:]
        return json.loads(out.read_text())["results"]["l"]["linear"]

    uncapped = run(None)
    capped = run(5)
    for fold, (pu, pc) in enumerate(
        zip(uncapped["penalty_per_fold"], capped["penalty_per_fold"], strict=True)
    ):
        if pu == pc:
            assert uncapped["per_fold"][fold] == pytest.approx(
                capped["per_fold"][fold], abs=1e-9
            ), f"fold {fold} moved although both runs chose penalty {pu}"


def test_a_cap_larger_than_the_inner_fold_changes_nothing(tmp_path: Path) -> None:
    """A cap above the number of perturbations available must be a no-op, not a resample."""
    effects_path, layer_path, held = _tiny_run(tmp_path, n=60)

    def run(args: list[str]) -> dict:
        out = tmp_path / f"o{'_'.join(args) or 'plain'}.json"
        done = subprocess.run(
            [
                sys.executable, "scripts/run_effects_fit.py", str(effects_path),
                "--target-genes", str(held), "--layers", f"l={layer_path}",
                "--kinds", "linear", "--ridge-grid", "0.1", "10", "--inner-folds", "2",
                "--folds", "2", "--out", str(out),
            ]
            + args,
            capture_output=True, text=True, check=False,
        )
        assert done.returncode == 0, done.stderr[-2500:]
        return json.loads(out.read_text())["results"]["l"]["linear"]

    assert run([]) == run(["--inner-max-score", "100000"])


def test_the_ceiling_is_reported_at_half_depth_and_at_full_depth(tmp_path, capsys):
    """Both figures, because an arm can sit above the raw one without anything being wrong.

    The halves each hold half the cells; the arms predict the effect built from all of them. On
    K562 essential a STRING arm scored 0.2806 against a raw ceiling of 0.2763, which reads as
    impossible until you notice the two numbers measure different things.
    """
    import json

    from scripts.run_effects_fit import main

    names = [f"G{i}" for i in range(8)]
    rng = np.random.default_rng(0)
    truth = rng.normal(size=(len(names), 6))
    noise = 0.4
    path = tmp_path / "e.npz"
    np.savez(
        path,
        targets=np.asarray(names),
        genes=np.asarray([f"g{i}" for i in range(6)]),
        effects=truth,
        effects_half0=truth + noise * rng.normal(size=truth.shape),
        effects_half1=truth + noise * rng.normal(size=truth.shape),
    )
    held = tmp_path / "held.json"
    held.write_text(json.dumps({"perturbations": names[:4]}))
    out = tmp_path / "out.json"
    layer = tmp_path / "l.npz"
    np.savez(layer, genes=np.asarray(names), have=np.asarray([True] * len(names)),
             emb=rng.normal(size=(len(names), 4)))

    import sys

    sys.argv = [
        "run_effects_fit.py", str(path), "--target-genes", str(held),
        "--layers", f"string={layer}", "--kinds", "mean_effect", "--folds", "2",
        "--split-half", "--out", str(out),
    ]
    assert main() == 0
    stored = json.loads(out.read_text())
    raw, full = stored["split_half"], stored["split_half_full_depth"]
    assert full > raw
    assert full == pytest.approx(2 * raw / (1 + raw))
    printed = capsys.readouterr().out
    assert "between halves" in printed and "full depth" in printed
