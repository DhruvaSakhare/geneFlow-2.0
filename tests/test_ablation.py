"""The ablation sweep: plan generation, identical seeds across arms, and the results table."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from geneflow.cli import build_parser
from geneflow.evaluation.ablation import (
    AblationPlan,
    AblationResults,
    RunSpec,
    screen_by_masking,
)

LAYERS = ["cell_embedding", "tf_activity", "space", "gnn"]
LINES = ["K562", "RPE1", "HepG2"]


@pytest.fixture
def plan() -> AblationPlan:
    return AblationPlan(layers=LAYERS, cell_lines=LINES, seed=7)


# --------------------------------------------------------------------------- plan


def test_full_model_comes_first(plan: AblationPlan) -> None:
    """Step one is the full model on every fold, so the sweep can stop there."""
    runs = plan.runs()
    assert [run.label for run in runs[: len(LINES)]] == ["full"] * len(LINES)
    assert all(run.layers == tuple(LAYERS) for run in runs[: len(LINES)])


def test_leave_one_out_drops_exactly_one_layer(plan: AblationPlan) -> None:
    for run in plan.leave_one_out_runs():
        assert len(run.layers) == len(LAYERS) - 1
        assert run.label not in run.layers
        assert set(run.layers) | {run.label} == set(LAYERS)


def test_layer_order_is_preserved(plan: AblationPlan) -> None:
    """Dropping a layer must not reorder the rest."""
    for run in plan.leave_one_out_runs():
        assert list(run.layers) == [layer for layer in LAYERS if layer != run.label]


def test_run_count(plan: AblationPlan) -> None:
    assert plan.n_runs() == len(LINES) * (1 + len(LAYERS))


def test_seeds_are_shared_across_arms_within_a_fold(plan: AblationPlan) -> None:
    """A difference between two runs must be the layer, not the seed."""
    by_line: dict[str, set[int]] = {}
    for run in plan.runs():
        by_line.setdefault(run.held_out_line, set()).add(run.seed)
    assert all(len(seeds) == 1 for seeds in by_line.values())
    assert len({next(iter(s)) for s in by_line.values()}) == len(LINES)  # folds differ


def test_run_ids_are_unique(plan: AblationPlan) -> None:
    runs = plan.runs()
    assert len({run.run_id for run in runs}) == len(runs)


def test_add_one_in_is_available_as_the_complementary_reading(plan: AblationPlan) -> None:
    plan.mode = "add_one_in"
    labels = {run.label for run in plan.runs()}
    assert "none" in labels and "full" in labels
    singles = [run for run in plan.runs() if run.label in LAYERS]
    assert all(len(run.layers) == 1 for run in singles)


def test_both_modes_includes_everything(plan: AblationPlan) -> None:
    plan.mode = "both"
    assert plan.n_runs() == len(LINES) * (1 + len(LAYERS) + 1 + len(LAYERS))


def test_plan_validates_its_inputs() -> None:
    with pytest.raises(ValueError, match="at least one conditioning layer"):
        AblationPlan(layers=[], cell_lines=LINES)
    with pytest.raises(ValueError, match="duplicate layers"):
        AblationPlan(layers=["go", "go"], cell_lines=LINES)
    with pytest.raises(ValueError, match="at least one fold"):
        AblationPlan(layers=LAYERS, cell_lines=[])
    with pytest.raises(ValueError, match="unknown ablation mode"):
        AblationPlan(layers=LAYERS, cell_lines=LINES, mode="vibes")


def test_plan_from_config() -> None:
    cfg = {
        "ablation": {"layers": LAYERS, "seed": 3, "mode": "leave_one_out"},
        "data": {"cell_lines": {line: {} for line in LINES}},
    }
    plan = AblationPlan.from_config(cfg)
    assert list(plan.layers) == LAYERS
    assert list(plan.cell_lines) == LINES
    assert plan.seed_for(LINES[0]) == 3


def test_plan_writes_jsonl(plan: AblationPlan, tmp_path) -> None:
    path = plan.to_jsonl(tmp_path / "sweep" / "plan.jsonl")
    lines = path.read_text().strip().splitlines()
    assert len(lines) == plan.n_runs()
    assert json.loads(lines[0])["label"] == "full"


def test_cli_args_round_trip(tmp_path) -> None:
    """The real parser accepts every generated run and reads back what the spec says."""
    plan = AblationPlan(layers=LAYERS, cell_lines=LINES, seed=7, mode="both")
    for run in plan.runs():
        args = build_parser().parse_args(run.cli_args("configs/train/default.yaml", tmp_path))
        assert args.command == "train"
        assert args.config == Path("configs/train/default.yaml")
        assert args.seed == run.seed
        assert args.held_out_line == run.held_out_line
        assert tuple(args.layers) == run.layers
        assert args.checkpoint_dir == tmp_path / run.run_id


# --------------------------------------------------------------------------- results


def _results(plan: AblationPlan, scores: dict[str, float]) -> AblationResults:
    """Record every run, scoring by its label."""
    results = AblationResults(primary_metric="delta_correlation")
    for run in plan.runs():
        results.record(run, {"delta_correlation": scores[run.label]})
    return results


def test_contribution_is_full_minus_without(plan: AblationPlan) -> None:
    scores = {"full": 0.50, "cell_embedding": 0.20, "tf_activity": 0.45, "space": 0.48, "gnn": 0.42}
    results = _results(plan, scores)
    assert results.contribution("cell_embedding") == pytest.approx(0.30)
    assert results.contribution("space") == pytest.approx(0.02)


def test_table_is_ordered_by_contribution(plan: AblationPlan) -> None:
    scores = {"full": 0.50, "cell_embedding": 0.20, "tf_activity": 0.45, "space": 0.48, "gnn": 0.42}
    table = _results(plan, scores).table()
    assert [row["layer"] for row in table] == ["cell_embedding", "gnn", "tf_activity", "space"]
    assert all(row["n_folds"] == len(LINES) for row in table)


def test_a_layer_that_hurts_gets_a_negative_contribution(plan: AblationPlan) -> None:
    """Removing a layer can improve things; the table has to be able to say so."""
    scores = {"full": 0.40, "cell_embedding": 0.40, "tf_activity": 0.40, "space": 0.40, "gnn": 0.55}
    assert _results(plan, scores).contribution("gnn") == pytest.approx(-0.15)


def test_only_folds_with_both_arms_are_compared(plan: AblationPlan) -> None:
    """A half-finished sweep must not compare different sets of lines."""
    results = AblationResults(primary_metric="delta_correlation")
    for run in plan.full_runs():
        results.record(run, {"delta_correlation": 0.5})
    # Only one fold of the 'minus space' arm has finished.
    partial = next(run for run in plan.leave_one_out_runs() if run.label == "space")
    results.record(partial, {"delta_correlation": 0.3})
    assert results.contribution("space") == pytest.approx(0.2)
    assert [row["n_folds"] for row in results.table()] == [1]


def test_unfinished_arm_raises_rather_than_guessing(plan: AblationPlan) -> None:
    results = AblationResults(primary_metric="delta_correlation")
    for run in plan.full_runs():
        results.record(run, {"delta_correlation": 0.5})
    with pytest.raises(KeyError, match="no fold has both"):
        results.contribution("gnn")


def test_missing_primary_metric_is_rejected() -> None:
    results = AblationResults(primary_metric="delta_correlation")
    spec = RunSpec("r", ("go",), "K562", 0, "full")
    with pytest.raises(KeyError, match="missing the primary metric"):
        results.record(spec, {"wasserstein": 1.0})


def test_mean_requires_a_finished_arm() -> None:
    with pytest.raises(KeyError, match="no completed runs"):
        AblationResults(primary_metric="m").mean("full")


# --------------------------------------------------------------------------- screen


def test_masking_screen_orders_least_attended_first() -> None:
    """A screen for ordering the sweep, never the reported contribution."""
    attention = {"space": 0.5, "gnn": 0.1, "go": 0.3}
    assert screen_by_masking(attention, ["space", "gnn", "go"]) == ["gnn", "go", "space"]


def test_screen_treats_an_unseen_layer_as_unattended() -> None:
    assert screen_by_masking({"space": 0.9}, ["space", "depmap"]) == ["depmap", "space"]
