"""Tests for expression normalisation.

Narrow by design: these cover the one option the cell-eval2 counts path depends on, where
the failure mode is that a matrix looks like counts and is not.
"""

from __future__ import annotations

import numpy as np
import pytest

from geneflow.data.preprocessing import (
    normalise_counts,
    select_genes,
    select_genes_by_detectability,
)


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


def test_detectability_prefers_a_stable_gene_over_a_noisy_one_at_the_same_level() -> None:
    """The whole point: two genes with the SAME mean, one steady and one noisy.

    Variance-based selection takes the noisy one. Detectability must take the steady one, because
    a knockdown-induced shift is visible against a small control spread and invisible against a
    large one.
    """
    rng = np.random.default_rng(0)
    n = 400
    steady = rng.normal(10.0, 0.2, n)
    noisy = rng.normal(10.0, 4.0, n)
    controls = np.stack([steady, noisy], axis=1).astype(np.float32)

    picked = select_genes_by_detectability(controls, n_top=1, gene_names=["STEADY", "NOISY"])
    assert picked == ["STEADY"]

    # And the default selector, on the same data, takes the other one -- which is the behaviour
    # this function exists to provide an alternative to.
    assert select_genes(controls, n_top=1, gene_names=["STEADY", "NOISY"]) == ["NOISY"]


def test_detectability_drops_genes_below_the_detection_floor() -> None:
    """An absent gene is perfectly stable at zero, and nothing can be measured in it.

    Ranking by dispersion alone would put it first, since its spread is zero. The floor is what
    stops "stable" from meaning "silent".
    """
    rng = np.random.default_rng(1)
    n = 200
    silent = np.zeros(n)
    expressed = rng.normal(5.0, 0.5, n)
    controls = np.stack([silent, expressed], axis=1).astype(np.float32)

    picked = select_genes_by_detectability(
        controls, n_top=2, gene_names=["SILENT", "EXPRESSED"], min_mean=0.1
    )
    assert picked == ["EXPRESSED"], "a gene at zero cannot carry a measurable shift"


def test_detectability_ranks_by_spread_relative_to_level_not_by_brightness() -> None:
    """A raw standard deviation would just re-rank by brightness, since spread grows with the mean.

    DIM is tighter in absolute terms; BRIGHT is tighter relative to its level. The coefficient of
    variation must prefer BRIGHT, or the criterion collapses into "pick the dimmest genes".
    """
    rng = np.random.default_rng(2)
    n = 400
    dim = rng.normal(1.0, 0.5, n)      # sd 0.5, cv 0.50
    bright = rng.normal(50.0, 2.5, n)  # sd 2.5, cv 0.05
    controls = np.clip(np.stack([dim, bright], axis=1), 0, None).astype(np.float32)

    assert select_genes_by_detectability(controls, n_top=1, gene_names=["DIM", "BRIGHT"]) == [
        "BRIGHT"
    ]


def test_detectability_computed_within_batch_ignores_a_pure_batch_offset() -> None:
    """A gene that is steady within every batch but sits at different levels between them.

    Pooled, it looks variable and is penalised. Within batch, it is what it is -- steady -- and the
    batch offset is not the gene's fault.
    """
    n = 200
    batch_labels = ["A"] * n + ["B"] * n
    rng = np.random.default_rng(3)
    shifted = np.concatenate([rng.normal(5.0, 0.1, n), rng.normal(25.0, 0.1, n)])
    even = rng.normal(15.0, 1.5, 2 * n)
    controls = np.stack([shifted, even], axis=1).astype(np.float32)

    pooled = select_genes_by_detectability(controls, n_top=1, gene_names=["SHIFTED", "EVEN"])
    within = select_genes_by_detectability(
        controls, n_top=1, gene_names=["SHIFTED", "EVEN"], batches=batch_labels
    )
    assert pooled == ["EVEN"], "pooled, the batch offset makes SHIFTED look variable"
    assert within == ["SHIFTED"], "within batch, SHIFTED is the steadier gene"


def test_detectability_refuses_to_run_without_control_cells() -> None:
    """Falling back to perturbed cells is the behaviour this function exists to avoid."""
    with pytest.raises(ValueError, match="refuses to fall back"):
        select_genes_by_detectability(np.zeros((0, 3), np.float32), n_top=2, gene_names="ABC")


def test_detectability_refuses_a_floor_above_the_data() -> None:
    """Silently returning nothing would read as "no gene is detectable" rather than a bad floor."""
    controls = np.full((10, 3), 0.5, dtype=np.float32)
    with pytest.raises(ValueError, match="above the data's range"):
        select_genes_by_detectability(controls, n_top=2, gene_names="ABC", min_mean=100.0)
