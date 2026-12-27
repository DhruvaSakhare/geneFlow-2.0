"""The split must carry batch labels, or every effect quietly becomes a pooled difference.

This is pinned as its own test because the failure was invisible: the loader logs "effects will be
computed within batch" at load time, truthfully, and the split dropped the labels one step later.
Every grid number produced before the fix was a pooled difference while the log said otherwise.
"""

from __future__ import annotations

import numpy as np

from geneflow.models.predictor import ExperimentKey, PopulationData
from scripts.run_grid_multicontext import _split


def _data() -> PopulationData:
    line = "ctx:L1"
    keys = [ExperimentKey(cell_line=line, target_gene=g) for g in ("AAA", "BBB", "HELD")]
    rng = np.random.default_rng(0)
    return PopulationData(
        control={line: rng.normal(size=(8, 4)).astype(np.float32)},
        perturbed={k: rng.normal(size=(8, 4)).astype(np.float32) for k in keys},
        feature_names=["G0", "G1", "G2", "G3"],
        control_batch={line: np.array(["b0"] * 4 + ["b1"] * 4)},
        perturbed_batch={k: np.array(["b0"] * 4 + ["b1"] * 4) for k in keys},
    )


def test_both_sides_keep_their_batch_labels() -> None:
    train, test = _split(_data(), "ctx:L1", {"HELD"})
    for name, side in (("train", train), ("test", test)):
        assert side.control_batch, f"{name} lost its control batch labels"
        assert side.perturbed_batch, f"{name} lost its perturbed batch labels"


def test_effects_are_differenced_within_batch_after_the_split() -> None:
    """The observable consequence: effect_per_batch returns one row per batch, not None."""
    train, test = _split(_data(), "ctx:L1", {"HELD"})
    for side in (train, test):
        for key in side.perturbed:
            per_batch = side.effect_per_batch(key)
            assert per_batch is not None, f"{key} fell back to a pooled difference"
            assert len(per_batch) == 2, f"{key} used {len(per_batch)} batches, expected 2"


def test_a_pooled_difference_differs_from_the_within_batch_one() -> None:
    """Without this the fix would be untestable: the two must be different quantities.

    A batch offset shared by controls and perturbed cells cancels within batch and does not cancel
    when pooled, so the fixture puts one there.
    """
    line = "ctx:L1"
    key = ExperimentKey(cell_line=line, target_gene="AAA")
    # Controls sit low in b0 and high in b1; perturbed cells are mostly in b1. Pooling therefore
    # attributes the batch offset to the perturbation.
    control = np.vstack([np.zeros((6, 3)), np.full((2, 3), 10.0)]).astype(np.float32)
    perturbed = np.vstack([np.ones((2, 3)), np.full((6, 3), 11.0)]).astype(np.float32)
    data = PopulationData(
        control={line: control},
        perturbed={key: perturbed},
        feature_names=["G0", "G1", "G2"],
        control_batch={line: np.array(["b0"] * 6 + ["b1"] * 2)},
        perturbed_batch={key: np.array(["b0"] * 2 + ["b1"] * 6)},
    )
    within = data.mean_effect(key)
    pooled = perturbed.mean(axis=0) - control.mean(axis=0)
    assert not np.allclose(within, pooled, atol=0.5), (
        "the fixture must make the two differ, or the test cannot detect the bug"
    )
    np.testing.assert_allclose(within, [1.0, 1.0, 1.0], atol=1e-5)
