"""The end-to-end scoring path: split, predict, score, tabulate.

The point of these tests is that the path runs and that the numbers mean what the report says
they mean — in particular that a baseline which only reproduces the control is *not* rewarded,
since that is the failure every one of these metrics exists to catch.
"""

from __future__ import annotations

import numpy as np
import pytest

from geneflow.data.splits import ContextHeldOutSplit
from geneflow.evaluation.report import (
    dataset_summary,
    format_scores,
    format_summary,
    run_baselines,
    score_context,
    score_predictor,
    split_for_context,
    split_for_perturbations,
)
from geneflow.models.predictor import ExperimentKey, PopulationData

GENES = ["GA", "GB", "GC", "GD"]
FEATURES = [f"g{i}" for i in range(12)]


def _population(seed: int = 0, lines: tuple[str, ...] = ("L1", "L2", "L3")) -> PopulationData:
    """Three contexts sharing one gene-level effect, so transfer is learnable in principle."""
    rng = np.random.default_rng(seed)
    effects = {gene: rng.normal(size=len(FEATURES)) * 2.0 for gene in GENES}
    control = {line: rng.normal(size=(60, len(FEATURES))) + i for i, line in enumerate(lines)}
    perturbed = {
        ExperimentKey(line, gene): control[line][:40] + effects[gene]
        for line in lines
        for gene in GENES
    }
    return PopulationData(control=control, perturbed=perturbed, feature_names=list(FEATURES))


def test_summary_reports_cells_and_perturbations_separately() -> None:
    """Cell count and perturbation count are different quantities and both get reported."""
    data = _population()
    summaries = {s.cell_line: s for s in dataset_summary(data)}
    assert set(summaries) == {"L1", "L2", "L3"}
    assert summaries["L1"].control_cells == 60
    assert summaries["L1"].perturbations == len(GENES)
    assert summaries["L1"].perturbed_cells == 40 * len(GENES)
    assert summaries["L1"].total_cells == 60 + 40 * len(GENES)
    assert summaries["L1"].median_cells_per_perturbation == 40.0


def test_summary_formats_as_a_table() -> None:
    text = format_summary(dataset_summary(_population()))
    assert "perturbations" in text
    assert "L1" in text


def test_leave_one_context_out_keeps_the_held_out_line_off_the_training_side() -> None:
    train, test = split_for_context(_population(), "L2")
    assert "L2" not in {key.cell_line for key in train.perturbed}
    assert test.cell_lines == ["L2"]
    assert {key.cell_line for key in test.perturbed} == {"L2"}


def test_holding_out_the_only_context_is_refused() -> None:
    data = _population(lines=("L1",))
    with pytest.raises(ValueError, match="no training perturbations"):
        split_for_context(data, "L1")


def test_perturbation_split_shares_the_context_but_not_the_gene() -> None:
    data = _population(lines=("K",))
    train, test = split_for_perturbations(data, "K", ["GC", "GD"])
    assert sorted(k.target_gene for k in train.perturbed) == ["GA", "GB"]
    assert sorted(k.target_gene for k in test.perturbed) == ["GC", "GD"]
    assert train.cell_lines == test.cell_lines == ["K"]


def test_perturbation_split_reports_a_gene_that_was_never_measured() -> None:
    data = _population(lines=("K",))
    with pytest.raises(KeyError, match="no observed population"):
        split_for_perturbations(data, "K", ["NOPE"])


def test_scoring_a_perfect_prediction() -> None:
    data = _population(lines=("K",))
    control = data.control["K"]
    observed = {
        key.target_gene: array for key, array in data.perturbed.items()
    }
    scores = score_context(observed, observed, control, feature_names=FEATURES, top_k=4)
    assert scores["delta_pearson"] == pytest.approx(1.0)
    # Higher-is-better: a perfect prediction ranks the correct gene first, so 1, not 0.
    assert scores["pert_discrimination"] == pytest.approx(1.0)
    assert scores["n_perturbations"] == len(GENES)


def test_scoring_a_control_copying_prediction_is_not_rewarded() -> None:
    """The failure mode the whole report exists to catch."""
    data = _population(lines=("K",))
    control = data.control["K"]
    observed = {key.target_gene: array for key, array in data.perturbed.items()}
    copied = {gene: control for gene in observed}
    scores = score_context(copied, observed, control, feature_names=FEATURES, top_k=4)
    assert np.isnan(scores["delta_pearson"])
    # Chance is 0.5 in either convention, the rank being symmetric about it.
    assert scores["pert_discrimination"] == pytest.approx(0.5, abs=0.3)


def test_a_resampled_control_scores_near_zero_not_high() -> None:
    """Resampling the control gives a non-flat effect, so it scores — but near chance.

    This is the honest version of the floor: ``ControlMeanBaseline(mode="cells")`` returns a
    bootstrap of the control cells, whose effect is sampling noise rather than exactly zero, so
    the correlation is defined. It must still come out near zero, or the metric is rewarding
    noise.
    """
    data = _population(lines=("K",))
    control = data.control["K"]
    observed = {key.target_gene: array for key, array in data.perturbed.items()}
    resampled = {gene: control[:40] for gene in observed}
    scores = score_context(resampled, observed, control, feature_names=FEATURES, top_k=4)
    assert abs(scores["delta_pearson"]) < 0.35


def test_the_additive_baseline_beats_the_control_mean_on_a_shared_effect() -> None:
    """With one effect shared across contexts, pooling the training lines should transfer."""
    data = _population()
    train, test = split_for_context(data, "L3")
    results = run_baselines(train, test, "L3", kinds=("control_mean", "additive"), seed=0)

    assert set(results) == {"control_mean", "additive"}
    assert results["additive"]["delta_pearson"] > 0.8
    assert np.isnan(results["control_mean"]["delta_pearson"])
    # Note the direction: a similarity, so the better arm scores HIGHER.
    assert (
        results["additive"]["wasserstein_similarity"]
        > results["control_mean"]["wasserstein_similarity"]
    )


def test_a_baseline_needing_an_external_asset_is_skipped_not_fatal() -> None:
    data = _population()
    train, test = split_for_context(data, "L1")
    results = run_baselines(train, test, "L1", kinds=("control_mean", "linear"), seed=0)
    assert "control_mean" in results
    assert "linear" not in results


def test_score_predictor_matches_run_baselines_for_one_kind() -> None:
    from geneflow.baselines.factory import build_baseline

    data = _population()
    train, test = split_for_context(data, "L2")
    direct = score_predictor(build_baseline("additive", seed=0), train, test, "L2")
    through = run_baselines(train, test, "L2", kinds=("additive",), seed=0)["additive"]
    assert direct["delta_pearson"] == pytest.approx(through["delta_pearson"])


def test_scores_format_as_a_table() -> None:
    data = _population()
    train, test = split_for_context(data, "L1")
    text = format_scores(run_baselines(train, test, "L1", kinds=("control_mean",)))
    assert "control_mean" in text
    assert "delta_pearson" in text


class TestContextFolds:
    """Leave-one-line-out folds, which is how the seven-line collection is scored."""

    def test_every_line_is_held_out_exactly_once(self) -> None:
        folds = ContextHeldOutSplit(["A", "B", "C", "D"]).folds()
        assert [fold.test_lines for fold in folds] == [["A"], ["B"], ["C"], ["D"]]

    def test_no_fold_leaks_its_test_line(self) -> None:
        for fold in ContextHeldOutSplit(["A", "B", "C", "D"]).folds():
            seen = set(fold.train_lines) | set(fold.val_lines)
            assert not seen & set(fold.test_lines)
            assert seen | set(fold.test_lines) == {"A", "B", "C", "D"}

    def test_validation_duty_moves_around_the_lines(self) -> None:
        """A fixed validation line would mean one line never contributes a gradient."""
        folds = ContextHeldOutSplit(["A", "B", "C", "D", "E"]).folds()
        assert len({tuple(fold.val_lines) for fold in folds}) > 1

    def test_folds_are_deterministic(self) -> None:
        first = ContextHeldOutSplit(["A", "B", "C"], seed=7).folds()
        second = ContextHeldOutSplit(["A", "B", "C"], seed=7).folds()
        assert [f.val_lines for f in first] == [f.val_lines for f in second]

    def test_one_line_cannot_be_held_out(self) -> None:
        with pytest.raises(ValueError, match="at least two"):
            ContextHeldOutSplit(["A"]).folds()

    def test_donor_scaling_accumulates_lines(self) -> None:
        folds = ContextHeldOutSplit(["A", "B", "C", "D", "E"]).donor_scaling_folds("A")
        sizes = [len(fold.train_lines) for fold in folds]
        assert sizes == [1, 2, 3]
        for smaller, larger in zip(folds, folds[1:], strict=False):
            assert set(smaller.train_lines) < set(larger.train_lines)

    def test_donor_scaling_holds_validation_fixed(self) -> None:
        folds = ContextHeldOutSplit(["A", "B", "C", "D", "E"]).donor_scaling_folds("A")
        assert len({tuple(fold.val_lines) for fold in folds}) == 1
        assert all(fold.test_lines == ["A"] for fold in folds)

    def test_donor_scaling_rejects_an_unknown_line(self) -> None:
        with pytest.raises(ValueError, match="not one of"):
            ContextHeldOutSplit(["A", "B", "C"]).donor_scaling_folds("Z")
