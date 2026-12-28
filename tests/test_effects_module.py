"""The shared effects writer, which both builders reach through.

The h5ad builder and the X-Atlas converter accumulate sums from different places and then hand
them to the same function, so these tests are what stops the two products drifting apart. The two
rules tested here are the ones this project has got wrong most often: a batch without controls is
SKIPPED rather than pooled, and each half of a perturbation is differenced against the matching
half of its own batch's controls.
"""

from __future__ import annotations

import numpy as np
import pytest

from geneflow.data.effects import write_effects_npz

GENES = ["A", "B", "C"]


def _write(tmp_path, groups, *, halves=False, min_cells=1, name="e.npz"):
    """``groups`` is (target, batch, [cells]) with one row of expression per cell."""
    sums, counts, fine_counts, targets, batches = [], [], [], [], []
    for target, batch, cells in groups:
        cells = np.asarray(cells, dtype=np.float64)
        targets.append(target)
        batches.append(batch)
        counts.append(len(cells))
        if halves:
            sums.append(cells[0::2].sum(axis=0))
            sums.append(cells[1::2].sum(axis=0))
            fine_counts.append(len(cells[0::2]))
            fine_counts.append(len(cells[1::2]))
        else:
            sums.append(cells.sum(axis=0))
            fine_counts.append(len(cells))
    out = tmp_path / name
    write_effects_npz(
        sums=np.stack(sums),
        counts=np.asarray(counts, dtype=np.float64),
        fine_counts=np.asarray(fine_counts, dtype=np.float64),
        group_target=np.asarray(targets),
        group_batch=np.asarray(batches),
        genes=GENES,
        control_label="NTC",
        out=str(out),
        halves=halves,
        min_cells=min_cells,
    )
    return np.load(out, allow_pickle=False)


def test_the_effect_is_the_mean_over_batches_of_a_within_batch_difference(tmp_path) -> None:
    stored = _write(
        tmp_path,
        [
            ("NTC", "b1", [[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]]),  # mean 2
            ("NTC", "b2", [[10.0, 10.0, 10.0]]),
            ("G1", "b1", [[5.0, 0.0, 0.0]]),  # 5 - 2 = 3 in A
            ("G1", "b2", [[10.0, 0.0, 0.0]]),  # 10 - 10 = 0 in A
        ],
    )
    assert list(stored["targets"]) == ["G1"]
    # (3, -2, -2) from b1 and (0, -10, -10) from b2, averaged.
    assert stored["effects"][0] == pytest.approx([1.5, -6.0, -6.0])
    assert stored["n_cells"][0] == 2
    assert stored["n_batches"][0] == 2


def test_a_batch_with_no_controls_is_skipped_not_pooled(tmp_path) -> None:
    """Pooling across batches is the confound the within-batch rule exists to avoid."""
    stored = _write(
        tmp_path,
        [
            ("NTC", "b1", [[2.0, 2.0, 2.0]]),
            ("G1", "b1", [[5.0, 0.0, 0.0]]),
            ("G1", "b2", [[100.0, 0.0, 0.0]]),  # no controls in b2
        ],
    )
    # b2 contributes nothing at all: the answer is b1's difference alone, not an average with it.
    assert stored["effects"][0] == pytest.approx([3.0, -2.0, -2.0])
    assert stored["n_batches"][0] == 1
    assert stored["n_cells"][0] == 1


def test_a_target_with_no_usable_batch_is_absent_rather_than_guessed(tmp_path) -> None:
    stored = _write(
        tmp_path,
        [
            ("NTC", "b1", [[2.0, 2.0, 2.0]]),
            ("G1", "b1", [[5.0, 0.0, 0.0]]),
            ("G2", "b2", [[5.0, 0.0, 0.0]]),
        ],
    )
    assert list(stored["targets"]) == ["G1"]


def test_the_halves_fold_back_to_exactly_the_pooled_effect(tmp_path) -> None:
    """The pooled answer must be identical with and without halves, not merely close.

    The halves are a second product of the same cells. If asking for them changed the effect, no
    margin could be compared against a ceiling measured beside it.
    """
    groups = [
        ("NTC", "b1", [[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [5.0, 6.0, 7.0]]),
        ("G1", "b1", [[9.0, 1.0, 1.0], [7.0, 3.0, 1.0]]),
        ("NTC", "b2", [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]),
        ("G1", "b2", [[4.0, 4.0, 4.0], [6.0, 6.0, 6.0], [8.0, 8.0, 8.0]]),
    ]
    plain = _write(tmp_path, groups, name="plain.npz")
    with_halves = _write(tmp_path, groups, halves=True, name="halves.npz")
    assert with_halves["effects"] == pytest.approx(plain["effects"], abs=1e-6)
    assert "effects_half0" in with_halves.files
    assert "effects_half1" in with_halves.files


def test_a_half_is_differenced_against_its_own_half_of_the_controls(tmp_path) -> None:
    """Cells alternate into halves, so half 0 of G1 must meet half 0 of its batch's controls."""
    stored = _write(
        tmp_path,
        [
            # halves: [1,1,1] and [5,5,5], so control means are 1 and 5
            ("NTC", "b1", [[1.0, 1.0, 1.0], [5.0, 5.0, 5.0]]),
            # halves: [10,0,0] and [20,0,0]
            ("G1", "b1", [[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]]),
        ],
        halves=True,
    )
    assert stored["effects_half0"][0] == pytest.approx([9.0, -1.0, -1.0])
    assert stored["effects_half1"][0] == pytest.approx([15.0, -5.0, -5.0])


def test_min_cells_drops_a_group_rather_than_averaging_one_cell(tmp_path) -> None:
    stored = _write(
        tmp_path,
        [
            ("NTC", "b1", [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]),
            ("G1", "b1", [[5.0, 0.0, 0.0]]),
            ("G2", "b1", [[5.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
        ],
        min_cells=2,
    )
    assert list(stored["targets"]) == ["G2"]


def test_the_control_profile_is_stored_beside_the_effects(tmp_path) -> None:
    """Without it a consumer sees no baseline expression, which is a different quantity."""
    stored = _write(
        tmp_path,
        [
            ("NTC", "b1", [[2.0, 2.0, 2.0]]),
            ("NTC", "b2", [[4.0, 4.0, 4.0]]),
            ("G1", "b1", [[5.0, 0.0, 0.0]]),
            ("G1", "b2", [[5.0, 0.0, 0.0]]),
        ],
    )
    assert stored["control_mean"] == pytest.approx([3.0, 3.0, 3.0])
    assert list(stored["genes"]) == GENES
