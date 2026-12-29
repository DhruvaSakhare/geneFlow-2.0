"""Tests for the frozen prepared dataset.

The artefact exists to stop a stale or mismatched dataset being read as a fresh one, so the tests
that matter here are the refusals. A prepared dataset that loads when it should not is worse than
having none at all: it produces numbers that look right.
"""

from __future__ import annotations

import numpy as np
import pytest

from geneflow.data.prepared import (
    PreparedManifest,
    PreparedMismatch,
    read_prepared,
    write_prepared,
)
from geneflow.models.predictor import ExperimentKey, PopulationData


def _manifest(**overrides) -> PreparedManifest:
    base = {
        "datasets": ["kolf21j"],
        "gene_axis_hash": "aaaa",
        "panel_hash": "bbbb",
        "effect_method": "within_batch",
        "batch_columns": {"kolf21j": "batch"},
        "max_cells_per_group": 200,
        "min_cells_per_group": 20,
        "control_label": "non-targeting",
        "log1p": True,
        "target_sum": 1e4,
        "seed": 0,
    }
    base.update(overrides)
    return PreparedManifest(**base)


def _population(n_features: int = 5, *, batched: bool = True) -> PopulationData:
    """A small population that carries batch labels by default.

    Batches are not decoration here. Without them ``effect_reliability`` is ``None`` for every
    experiment, so a test asserting that reliability survives the round trip would pass against an
    empty dict -- which is the vacuous-test shape this project keeps tripping over.
    """
    rng = np.random.default_rng(0)
    control = rng.normal(size=(30, n_features)).astype(np.float32)
    keys = [ExperimentKey("LINE", "AAA"), ExperimentKey("LINE", "BBB")]
    shifts = {keys[0]: 1.0, keys[1]: -2.0}
    # Two batches per experiment, offset against each other, so the batches disagree by a
    # measurable amount and reliability is a real number.
    batch_of_cell = np.asarray(["b0"] * 5 + ["b1"] * 5)
    perturbed = {
        key: np.concatenate(
            [control[:5] + shift, control[5:10] + shift + 0.3],
        ).astype(np.float32)
        for key, shift in shifts.items()
    }
    return PopulationData(
        control={"LINE": control},
        perturbed=perturbed,
        feature_names=[f"G{i}" for i in range(n_features)],
        control_batch={"LINE": np.asarray(["b0"] * 15 + ["b1"] * 15)} if batched else None,
        perturbed_batch={key: batch_of_cell for key in perturbed} if batched else None,
    )


def test_round_trip_preserves_the_effects_exactly(tmp_path) -> None:
    """The stored effect must be the effect, not something recomputed on read.

    Recomputation is how two consumers get different numbers out of one artefact, so this compares
    against the effects as the source population reported them rather than against a formula.
    """
    source = _population()
    panel = list(source.feature_names or [])
    write_prepared(tmp_path / "ds", source, _manifest(), panel=panel)
    loaded, manifest = read_prepared(tmp_path / "ds")

    assert manifest.n_perturbations == 2
    for key in source.experiments:
        np.testing.assert_allclose(loaded.mean_effect(key), source.mean_effect(key), atol=1e-5)


def test_refuses_a_dataset_built_for_a_different_question(tmp_path) -> None:
    """The whole point. A changed effect method means the numbers mean something else."""
    write_prepared(tmp_path / "ds", _population(), _manifest(), panel=["G0"])
    with pytest.raises(PreparedMismatch, match="effect_method"):
        read_prepared(tmp_path / "ds", expect=_manifest(effect_method="pooled"))


def test_refuses_a_changed_gene_axis(tmp_path) -> None:
    """The cached-basis collision, in its new home.

    A basis reused across a changed gene axis read columns as the wrong genes earlier today. The
    same mistake with a stored effect matrix would be worse, because no shape would disagree and
    nothing downstream would notice.
    """
    write_prepared(tmp_path / "ds", _population(), _manifest(), panel=["G0"])
    with pytest.raises(PreparedMismatch, match="gene_axis_hash"):
        read_prepared(tmp_path / "ds", expect=_manifest(gene_axis_hash="zzzz"))


def test_refuses_a_directory_with_no_manifest(tmp_path) -> None:
    """An artefact that cannot say what it means must not be read at all."""
    bare = tmp_path / "bare"
    bare.mkdir()
    with pytest.raises(FileNotFoundError, match="manifest"):
        read_prepared(bare)


def test_reports_every_differing_field_not_just_the_first(tmp_path) -> None:
    """A rebuild should be driven by the whole disagreement, not one field per attempt."""
    write_prepared(tmp_path / "ds", _population(), _manifest(), panel=["G0"])
    with pytest.raises(PreparedMismatch) as caught:
        read_prepared(
            tmp_path / "ds",
            expect=_manifest(effect_method="pooled", seed=7, log1p=False),
        )
    message = str(caught.value)
    for name in ("effect_method", "seed", "log1p"):
        assert name in message, f"{name} differs but was not reported"


def test_refuses_to_write_an_empty_dataset(tmp_path) -> None:
    """An empty artefact would load without error and score nothing."""
    empty = PopulationData(control={"LINE": np.zeros((3, 4), dtype=np.float32)})
    with pytest.raises(ValueError, match="no experiments"):
        write_prepared(tmp_path / "ds", empty, _manifest(), panel=["G0"])


def test_reliability_survives_the_round_trip(tmp_path) -> None:
    """A stored field that is never read is a guard that has quietly stopped guarding.

    The reconstructed population cannot recompute reliability -- its effects are already
    differenced and it has no batch labels -- so if the read path dropped the stored values,
    conservative DE calling would silently fall back to treating every effect as equally trusted.
    """
    source = _population()
    write_prepared(tmp_path / "ds", source, _manifest(), panel=list(source.feature_names or []))
    _, manifest = read_prepared(tmp_path / "ds")

    stored = manifest.notes["reliability"]
    assert set(stored) == {"LINE|AAA", "LINE|BBB"}, (
        "every experiment with two batches should carry a reliability value; an empty dict here "
        "would mean the fixture lost its batch labels and the test proves nothing"
    )
    assert all(np.isfinite(v) for v in stored.values())

    # And the same fixture without batches must yield nothing, so the assertion above is known to
    # be testing the batch path rather than passing for an unrelated reason.
    write_prepared(tmp_path / "flat", _population(batched=False), _manifest(), panel=["G0"])
    _, flat = read_prepared(tmp_path / "flat")
    assert flat.notes["reliability"] == {}
