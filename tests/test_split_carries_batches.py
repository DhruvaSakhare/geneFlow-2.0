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


def test_restricting_to_a_panel_keeps_the_batch_labels() -> None:
    """The actual culprit: the grid always passes a gene panel, so every run went through here.

    Batch labels index cells. Narrowing the gene axis touches no cell, so they must survive.
    """
    from geneflow.data.loaders import _restrict_to_panel

    data = _data()
    narrowed = _restrict_to_panel(data, data.feature_names, ["G1", "G3"])
    assert narrowed.control_batch, "the panel restriction dropped the control batch labels"
    assert narrowed.perturbed_batch, "the panel restriction dropped the perturbed batch labels"
    for key in narrowed.perturbed:
        per_batch = narrowed.effect_per_batch(key)
        assert per_batch is not None
        assert per_batch.shape == (2, 2), "two batches, two panel genes"


def test_the_whole_chain_from_panel_to_split_keeps_them() -> None:
    """Each step passed on its own while the chain still pooled, so the chain is pinned too."""
    from geneflow.data.loaders import _restrict_to_panel

    data = _data()
    narrowed = _restrict_to_panel(data, data.feature_names, ["G0", "G1", "G2"])
    train, test = _split(narrowed, "ctx:L1", {"HELD"})
    for name, side in (("train", train), ("test", test)):
        for key in side.perturbed:
            assert side.effect_per_batch(key) is not None, (
                f"{name} fell back to a pooled difference for {key}"
            )


def test_a_control_batch_missing_the_scored_line_is_refused() -> None:
    """Silently setting None here is what let the previous fix look like it worked."""
    import pytest

    data = _data()
    mismatched = PopulationData(
        control=data.control,
        perturbed=data.perturbed,
        feature_names=data.feature_names,
        control_batch={"ctx:OTHER": np.array(["b0"] * 8)},
        perturbed_batch=data.perturbed_batch,
    )
    with pytest.raises(SystemExit, match="key mismatch"):
        _split(mismatched, "ctx:L1", {"HELD"})


def test_merging_datasets_keeps_their_batch_labels() -> None:
    """The origin of the bug, upstream of both earlier fixes.

    merge_populations stacked the matrices and dropped the label dicts, so fixing the panel
    restriction and the split changed nothing: the labels were already gone before either ran.
    """
    from geneflow.data.multi import merge_populations

    a_key = ExperimentKey(cell_line="ctx:A", target_gene="AAA")
    b_key = ExperimentKey(cell_line="ctx:B", target_gene="BBB")
    a = PopulationData(
        control={"ctx:A": np.zeros((4, 3), np.float32)},
        perturbed={a_key: np.ones((4, 3), np.float32)},
        feature_names=["G0", "G1", "G2"],
        control_batch={"ctx:A": np.array(["b0", "b0", "b1", "b1"])},
        perturbed_batch={a_key: np.array(["b0", "b0", "b1", "b1"])},
    )
    b = PopulationData(
        control={"ctx:B": np.zeros((4, 3), np.float32)},
        perturbed={b_key: np.ones((4, 3), np.float32)},
        feature_names=["G0", "G1", "G2"],
        control_batch={"ctx:B": np.array(["c0", "c0", "c1", "c1"])},
        perturbed_batch={b_key: np.array(["c0", "c0", "c1", "c1"])},
    )

    merged = merge_populations({"a": a, "b": b})
    assert merged.control_batch is not None, "the merge dropped the control batch labels"
    assert set(merged.control_batch) == {"ctx:A", "ctx:B"}
    assert merged.perturbed_batch is not None
    for key in (a_key, b_key):
        assert merged.effect_per_batch(key) is not None
        assert len(merged.effect_per_batch(key)) == 2

    # One dataset's batch names must not reach another's cells: the labels are keyed per
    # population, so ctx:A is still differenced against b0/b1 and never against c0/c1.
    assert set(merged.control_batch["ctx:A"]) == {"b0", "b1"}
    assert set(merged.control_batch["ctx:B"]) == {"c0", "c1"}


def test_merging_datasets_without_labels_stays_none() -> None:
    """An empty dict would read as "labels exist" and skip every batch for want of a match."""
    from geneflow.data.multi import merge_populations

    key = ExperimentKey(cell_line="ctx:A", target_gene="AAA")
    plain = PopulationData(
        control={"ctx:A": np.zeros((2, 2), np.float32)},
        perturbed={key: np.ones((2, 2), np.float32)},
        feature_names=["G0", "G1"],
    )
    merged = merge_populations({"a": plain})
    assert merged.control_batch is None
    assert merged.perturbed_batch is None
    assert merged.effect_per_batch(key) is None
