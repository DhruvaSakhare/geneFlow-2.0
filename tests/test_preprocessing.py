"""Tests for expression normalisation.

Narrow by design: these cover the one option the cell-eval2 counts path depends on, where
the failure mode is that a matrix looks like counts and is not.
"""

from __future__ import annotations

import numpy as np

from geneflow.data.preprocessing import normalise_counts


def test_target_sum_none_leaves_counts_untouched() -> None:
    """The counts path needs integers to stay integers, which any scaling destroys.

    cell-eval2's vcc2026 profile pins input_type="counts" and rejects fractional values. Turning
    off log1p alone LOOKS like it yields counts and does not: library-size scaling divides by a
    per-cell total, so 7 counts in a cell of 1,000 becomes 70.0 and a cell of 999 becomes 70.07.
    The scorer then refuses the real side of the comparison, which reads as a problem with the
    model's output rather than with the data's units.
    """
    counts = np.array([[7.0, 0.0, 993.0], [3.0, 5.0, 991.0]], dtype=np.float32)

    untouched = normalise_counts(counts, target_sum=None, log1p=False)
    np.testing.assert_array_equal(untouched, counts)
    assert np.all(untouched == np.rint(untouched)), "counts must survive as integers"

    # The default path is what made them fractional, which is correct for every other consumer.
    scaled = normalise_counts(counts, log1p=False)
    assert not np.all(scaled == np.rint(scaled))

    # None still composes with log1p, for a log of raw counts rather than of a scaled library.
    logged = normalise_counts(counts, target_sum=None, log1p=True)
    np.testing.assert_allclose(logged, np.log1p(counts), rtol=1e-6)


def test_an_all_zero_cell_survives_unscaled_normalisation() -> None:
    """The zero-total guard is skipped when there is no division, so it must not reintroduce one."""
    counts = np.zeros((2, 3), dtype=np.float32)
    np.testing.assert_array_equal(normalise_counts(counts, target_sum=None, log1p=False), counts)
