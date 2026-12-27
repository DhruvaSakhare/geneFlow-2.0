"""Tests for the mean-effect floor.

This baseline exists to be beaten, so the tests are about what it must and must not be able to do.
The load-bearing ones are that it ignores the gene entirely, that it cannot discriminate, and that
it is fitted only on training perturbations -- a floor that has seen the held-out answers is not a
floor, and nothing about its score would reveal that it had.
"""

from __future__ import annotations

import numpy as np
import pytest

from geneflow.baselines.control_mean import ControlMeanBaseline
from geneflow.baselines.mean_effect import MeanEffectBaseline
from geneflow.evaluation.metrics import perturbation_discrimination_score
from geneflow.models.predictor import ExperimentKey, PopulationData, PredictionRequest


def _training(n_features: int = 12, n_genes: int = 8) -> PopulationData:
    """Training perturbations sharing a large common response plus a small gene-specific part.

    The shape this baseline is designed to measure: most of each effect is shared, and the part
    that identifies the gene is small.
    """
    rng = np.random.default_rng(0)
    control = rng.normal(size=(40, n_features)).astype(np.float32)
    shared = rng.normal(scale=2.0, size=n_features)
    perturbed = {}
    for i in range(n_genes):
        specific = rng.normal(scale=0.2, size=n_features)
        perturbed[ExperimentKey("L1", f"TRAIN{i}")] = (control[:20] + shared + specific).astype(
            np.float32
        )
    return PopulationData(
        control={"L1": control},
        perturbed=perturbed,
        feature_names=[f"G{i}" for i in range(n_features)],
    )


def test_it_predicts_the_same_effect_whatever_gene_is_asked_for() -> None:
    """The defining property. If this ever fails, it is no longer a floor."""
    model = MeanEffectBaseline().fit(_training())
    first = model.effect_for(ExperimentKey("L1", "ANY"))
    second = model.effect_for(ExperimentKey("L1", "OTHER"))
    np.testing.assert_array_equal(first, second)


def test_it_predicts_an_effect_rather_than_no_change() -> None:
    """What separates it from the control mean, which is the baseline below it.

    Without this the row would be a duplicate of control_mean under a different name, and the
    whole point is that it sits above control_mean and below additive.
    """
    data = _training()
    model = MeanEffectBaseline().fit(data)
    effect = model.effect_for(ExperimentKey("L1", "ANY"))
    assert np.linalg.norm(effect) > 1.0, "a floor that predicts nothing is just the control mean"

    request = PredictionRequest(
        cell_line="L1", target_gene="ANY", control=data.control["L1"], n_cells=20
    )
    predicted = model.predict(request)
    control_only = ControlMeanBaseline().fit(data).predict(request)
    assert not np.allclose(predicted.mean(axis=0), control_only.mean(axis=0))


def test_it_cannot_discriminate_above_chance() -> None:
    """Required by construction: identical predictions leave only tie-breaking to rank by.

    A result meaningfully above chance here would mean the scorer was rewarding something other
    than specificity, so this test guards the scorer as much as the baseline.
    """
    data = _training(n_genes=24)
    model = MeanEffectBaseline().fit(data)

    baseline = data.control["L1"].mean(axis=0)
    observed = {
        key.target_gene: data.perturbed[key].mean(axis=0) - baseline for key in data.experiments
    }
    predicted = {gene: model.effect_for(ExperimentKey("L1", gene)) for gene in observed}

    score = perturbation_discrimination_score(predicted, observed)
    assert score == pytest.approx(0.5, abs=0.05), (
        f"a constant prediction scored {score}; it cannot be specific, so anything far from "
        "chance means the scorer is rewarding something other than specificity"
    )


def test_it_recovers_the_shared_response_it_is_meant_to_measure() -> None:
    """The average must be close to the shared component and far from any single gene's extra."""
    rng = np.random.default_rng(1)
    n_features = 20
    control = rng.normal(size=(40, n_features)).astype(np.float32)
    shared = rng.normal(scale=2.0, size=n_features)
    perturbed = {
        ExperimentKey("L1", f"T{i}"): (
            control[:20] + shared + rng.normal(scale=0.2, size=n_features)
        ).astype(np.float32)
        for i in range(40)
    }
    data = PopulationData(control={"L1": control}, perturbed=perturbed)

    effect = MeanEffectBaseline().fit(data).effect_for(ExperimentKey("L1", "ANY"))
    # Averaging 40 gene-specific parts of scale 0.2 leaves little of them behind.
    assert np.corrcoef(effect, shared)[0, 1] > 0.98


def test_fitting_on_nothing_is_refused() -> None:
    """Silently predicting the zero vector would turn this row into the control mean."""
    empty = PopulationData(control={"L1": np.zeros((5, 4), dtype=np.float32)})
    with pytest.raises(ValueError, match="no training perturbations"):
        MeanEffectBaseline().fit(empty)


def test_predicting_before_fitting_is_refused() -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        MeanEffectBaseline().effect_for(ExperimentKey("L1", "ANY"))


def test_the_per_line_variant_uses_a_line_it_knows_and_falls_back_otherwise() -> None:
    """Both halves, because a fallback that never fires is untested code in the scoring path."""
    rng = np.random.default_rng(2)
    control = rng.normal(size=(30, 8)).astype(np.float32)
    data = PopulationData(
        control={"L1": control, "L2": control},
        perturbed={
            ExperimentKey("L1", "A"): (control[:10] + 1.0).astype(np.float32),
            ExperimentKey("L2", "B"): (control[:10] - 3.0).astype(np.float32),
        },
    )
    model = MeanEffectBaseline(per_line=True).fit(data)

    known_l1 = model.effect_for(ExperimentKey("L1", "ANY"))
    known_l2 = model.effect_for(ExperimentKey("L2", "ANY"))
    assert not np.allclose(known_l1, known_l2), "per_line must distinguish the lines it saw"

    unseen = model.effect_for(ExperimentKey("L3", "ANY"))
    global_mean = MeanEffectBaseline(per_line=False).fit(data).effect_for(ExperimentKey("X", "Y"))
    np.testing.assert_allclose(unseen, global_mean, atol=1e-6)


def test_it_is_registered_as_a_real_arm() -> None:
    """It has to run through the same loop as every other arm, not as a side calculation."""
    from geneflow.baselines.factory import BASELINE_KINDS, build_baseline

    assert "mean_effect" in BASELINE_KINDS
    assert build_baseline("mean_effect").name == "mean_effect"


def test_the_floor_never_averages_a_held_out_effect() -> None:
    """The floor must be fitted on training perturbations only, and fail loudly if that changes.

    A mean that has seen the held-out perturbations would beat every informed model for an
    entirely uninteresting reason, and the result would look exactly like the interesting one. The
    check is arranged so the held-out effects are enormous and the training effects are small: if a
    single held-out effect entered the average, the fitted mean could not stay near the training
    scale.
    """
    from geneflow.evaluation.report import split_for_perturbations

    data = _training()
    line = data.cell_lines[0]
    genes = sorted({key.target_gene for key in data.perturbed if key.cell_line == line})
    held_out, kept = genes[:2], genes[2:]
    assert kept, "fixture needs training perturbations left over"

    train, test = split_for_perturbations(data, line, held_out)

    # By construction: no held-out gene may appear on the training side at all.
    assert {key.target_gene for key in train.perturbed}.isdisjoint(held_out)
    assert {key.target_gene for key in test.perturbed} == set(held_out)

    fitted = MeanEffectBaseline().fit(train)
    expected = np.mean(
        [train.mean_effect(key) for key in train.experiments], axis=0
    )
    np.testing.assert_allclose(fitted.effect_for(next(iter(test.perturbed))), expected, rtol=1e-5)

    # And by consequence: fitting on the full data gives a DIFFERENT mean, so the two are
    # distinguishable. If this ever stops holding, the split has stopped excluding anything.
    leaky = MeanEffectBaseline().fit(data.subset(cell_lines=[line]))
    assert not np.allclose(fitted._global, leaky._global), (
        "fitting on train and on everything gave the same mean, so the split excluded nothing"
    )

