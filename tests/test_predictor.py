"""Tests for PopulationData, the quantity every arm is fitted and scored on.

The effect vector is the training target for the closed-form arms and the thing every metric is
computed from, so a systematic error here is invisible everywhere and fatal everywhere. These
tests are built so that the wrong behaviour fails them, rather than so that the right behaviour
passes.
"""

from __future__ import annotations

import numpy as np
import pytest

from geneflow.models.predictor import ExperimentKey, PopulationData


def test_within_batch_effect_removes_a_batch_offset() -> None:
    """The reason this exists: a pooled control mean turns a batch offset into biology.

    Constructed as the real confound. Two batches, a large additive offset on batch b1 (think
    sequencing depth or a different day), and a true knockdown effect that is identical in both.
    The perturbed cells are drawn unevenly across batches, which is what makes the pooled estimate
    wrong rather than merely noisy.

    Pooling controls across both batches leaves part of that offset in the effect. Differencing
    within each batch cancels it exactly, so the recovered effect is the true one.
    """
    n_features = 6
    true_effect = np.arange(n_features, dtype=np.float64) - 2.0
    offset = np.full(n_features, 10.0)

    # 20 controls in b0, 20 in b1; b1 carries the offset.
    control = np.vstack([np.zeros((20, n_features)), np.tile(offset, (20, 1))])
    control_batch = np.array(["b0"] * 20 + ["b1"] * 20)

    # Perturbed cells: 5 in b0, 35 in b1 -- deliberately lopsided.
    perturbed = np.vstack([
        np.tile(true_effect, (5, 1)),
        np.tile(true_effect + offset, (35, 1)),
    ])
    perturbed_batch = np.array(["b0"] * 5 + ["b1"] * 35)

    key = ExperimentKey("LINE", "GENE")
    pooled = PopulationData(control={"LINE": control}, perturbed={key: perturbed})
    matched = PopulationData(
        control={"LINE": control},
        perturbed={key: perturbed},
        control_batch={"LINE": control_batch},
        perturbed_batch={key: perturbed_batch},
    )

    np.testing.assert_allclose(matched.mean_effect(key), true_effect, atol=1e-9)

    pooled_error = float(np.abs(pooled.mean_effect(key) - true_effect).max())
    assert pooled_error > 1.0, (
        "the fixture does not actually confound the pooled estimate, so it proves nothing"
    )


def test_effect_reliability_separates_a_replicating_effect_from_noise() -> None:
    """The free by-product: does this knockdown do the same thing in every batch?"""
    n_features = 8
    effect = np.ones(n_features) * 2.0
    control = np.zeros((40, n_features))
    control_batch = np.array(["b0"] * 20 + ["b1"] * 20)

    consistent = ExperimentKey("LINE", "CONSISTENT")
    erratic = ExperimentKey("LINE", "ERRATIC")
    data = PopulationData(
        control={"LINE": control},
        perturbed={
            # Same effect in both batches.
            consistent: np.tile(effect, (20, 1)),
            # Opposite effects in the two batches: the mean survives, the agreement does not.
            erratic: np.vstack([np.tile(effect, (10, 1)), np.tile(-effect * 0.9, (10, 1))]),
        },
        control_batch={"LINE": control_batch},
        perturbed_batch={
            consistent: np.array(["b0"] * 10 + ["b1"] * 10),
            erratic: np.array(["b0"] * 10 + ["b1"] * 10),
        },
    )
    assert data.effect_reliability(consistent) == pytest.approx(0.0, abs=1e-9)
    assert data.effect_reliability(erratic) > 1.0


def test_effect_per_batch_is_none_without_labels() -> None:
    """Callers must be able to tell that they are getting the pooled quantity."""
    key = ExperimentKey("LINE", "GENE")
    data = PopulationData(
        control={"LINE": np.zeros((5, 3))},
        perturbed={key: np.ones((5, 3))},
    )
    assert data.effect_per_batch(key) is None
    assert data.effect_reliability(key) is None
