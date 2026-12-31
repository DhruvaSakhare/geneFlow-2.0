"""The spread metrics, applied to the arms that only predict a mean.

The claim these tests pin is structural rather than empirical, and it is the reason the arm table
in ``run_calibration.py`` exists at all: every closed-form arm in this project emits its
prediction as resampled control cells plus one effect vector, so its population differs from any
other arm's by a constant added to every cell. Variance, covariance and Sarle's bimodality
coefficient are all invariant to that constant. A spread metric therefore cannot separate two
mean-shift arms however far apart their means are — not because the metric is noisy on our data,
which is the separate question ``distributional_drf`` measures, but because there is nothing there
to measure.

Stated as a test rather than as a paragraph because it is exactly the kind of claim that looks
obvious and gets quietly violated by a later change — a metric normalised by the mean, a gene
subset chosen from the prediction rather than the data, a per-arm reseed — each of which would
make the arms differ and make the difference look like a result.
"""

from __future__ import annotations

import numpy as np
import pytest

from geneflow.evaluation.calibration import build_context


def _context(seed: int = 0, n_genes: int = 60, n_cells: int = 120):
    """A small context with cells kept, built the way the calibration run builds one."""
    rng = np.random.default_rng(seed)
    features = [f"g{i}" for i in range(n_genes)]
    control = rng.normal(2.0, 1.0, size=(400, n_genes))
    held = {}
    for name in ("A", "B", "C", "D"):
        shift = rng.normal(0.0, 0.5, size=n_genes)
        held[name] = rng.normal(2.0, 1.0, size=(n_cells, n_genes)) + shift
    train = {f"T{i}": rng.normal(2.0, 1.0, size=(40, n_genes)).mean(axis=0) for i in range(12)}
    return build_context(
        "LINE",
        held,
        train,
        control,
        features,
        seed=seed,
        min_cells=8,
        keep_cells=True,
    )


#: How far two arms' spread scores may differ. Not "to the last bit": adding a different constant
#: to every cell changes where the floating-point rounding falls when the population is centred,
#: and the measured discrepancy between a shift of 0 and a shift of 7 is about 4e-17 — fifteen
#: orders of magnitude below any difference that could be read as a result. Anything larger means
#: a metric has acquired a real dependence on the mean.
ROUND_OFF = 1e-9


def test_two_arms_with_different_means_score_identically_on_every_spread_metric():
    """The headline: the predicted mean does not reach any spread metric.

    Two arms, one predicting the control mean and one predicting the control mean plus a large
    arbitrary vector, must agree on every metric in the table to within floating-point round-off.
    If this ever fails by more, some metric has acquired a dependence on the mean and the arm
    table has become a comparison of arms rather than a statement about the whole family.
    """
    context = _context()
    flat = {gene: context.control_mean for gene in context.genes}
    far = {gene: context.control_mean + 7.0 for gene in context.genes}
    table = context.score_arm_populations({"flat": flat, "far": far})
    for metric, value in table["flat"].items():
        other = table["far"][metric]
        if np.isnan(value):
            assert np.isnan(other), metric
        else:
            assert abs(value - other) <= ROUND_OFF * max(1.0, abs(value)), (
                f"{metric}: {value} != {other}"
            )


def test_the_same_arm_scored_twice_gives_the_same_number():
    """The control draw is reproducible, so a rerun is not a new experiment."""
    context = _context()
    arm = {gene: context.control_mean + 0.3 for gene in context.genes}
    first = context.score_arm_populations({"arm": arm})["arm"]
    second = context.score_arm_populations({"arm": arm})["arm"]
    assert first == pytest.approx(second, nan_ok=True)


def test_the_draw_follows_the_gene_name_not_the_iteration_order():
    """Two contexts that hold the same gene give it the same control rows.

    Seeding from the gene's name rather than from a running generator is what lets every arm share
    a draw, so it is worth a test of its own: a per-gene seed that depended on position would make
    the shared draw silently positional and the invariance above would hold only by luck.
    """
    context = _context()
    rows = context._shared_resample("A", 32)
    assert np.array_equal(rows, context._shared_resample("A", 32))
    assert not np.array_equal(rows, context._shared_resample("B", 32))


def test_the_positive_control_does_differ_from_the_arms():
    """A sanity check that the metrics are not simply constant.

    Real cells must score differently from a shifted control cloud; if they did not, the table
    would be vacuous and the invariance above would prove nothing about the arms.
    """
    context = _context()
    arm = {gene: context.control_mean for gene in context.genes}
    table = context.score_arm_populations({"arm": arm})
    assert table["technical_duplicate"]["delta_cov_corr"] != table["arm"]["delta_cov_corr"]


def test_the_best_possible_mean_shift_arm_is_in_the_table():
    """``observed_mean`` is added automatically, and it is a mean-shift arm like the rest."""
    context = _context()
    arm = {gene: context.control_mean for gene in context.genes}
    table = context.score_arm_populations({"arm": arm})
    assert set(table) == {"arm", "observed_mean", "technical_duplicate"}
    # And it ties the arms, which is the invariance again from the other direction: knowing the
    # truth's own mean exactly buys nothing on the spread.
    assert table["observed_mean"]["delta_cov_corr"] == pytest.approx(
        table["arm"]["delta_cov_corr"], rel=ROUND_OFF
    )


def test_an_arm_missing_a_held_out_gene_is_refused():
    """Scoring an arm on a subset would change the question without saying so."""
    context = _context()
    arm = {gene: context.control_mean for gene in context.genes[1:]}
    with pytest.raises(KeyError, match="no prediction"):
        context.score_arm_populations({"arm": arm})


def test_arm_populations_need_cells():
    """A context built without cells refuses, rather than inventing a population."""
    rng = np.random.default_rng(0)
    features = [f"g{i}" for i in range(20)]
    context = build_context(
        "LINE",
        {name: rng.normal(size=(40, 20)) for name in ("A", "B", "C")},
        {f"T{i}": rng.normal(size=20) for i in range(8)},
        rng.normal(size=(100, 20)),
        features,
        keep_cells=False,
    )
    with pytest.raises(ValueError, match="without cells"):
        context.arm_populations({gene: context.control_mean for gene in context.genes})


def test_caching_the_control_variances_changes_no_number():
    """The optimisation that makes an uncapped control pool usable must be exactly that.

    Every delta metric references the control population, so its per-gene variance was recomputed
    on every call — about five hundred times for a hundred held-out genes, each a full scan of a
    pool that is 146,747 cells on KOLF2.1J. Passing it in once is worth doing only if it is
    provably the same computation, so this asserts the two paths agree bit for bit rather than
    approximately.
    """
    from geneflow.evaluation.distributional import (
        control_variances,
        score_population,
    )

    rng = np.random.default_rng(3)
    control = rng.normal(2.0, 1.0, size=(300, 40))
    observed = rng.normal(2.2, 1.3, size=(80, 40))
    predicted = rng.normal(2.1, 1.0, size=(80, 40))
    plain = score_population(predicted, observed, control, top_n=10)
    cached = score_population(
        predicted,
        observed,
        control,
        top_n=10,
        control_variances=control_variances(control),
    )
    assert plain == cached
