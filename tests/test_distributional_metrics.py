"""Known-answer tests for the distributional metrics.

The load-bearing ones are the two that encode the reason this module exists: that a prediction
built from resampled control cells plus a mean shift — which is what every closed-form arm in this
project produces — scores near-perfectly on the RAW covariance metrics and at zero on the DELTA
ones, and that a bimodal response is invisible to the mean and visible here.
"""

from __future__ import annotations

import numpy as np
import pytest

from geneflow.evaluation.calibrated import dynamic_range_fraction
from geneflow.evaluation.distributional import (
    CELLS_PER_GENE,
    DELTA_REFERENCED,
    MAX_COVARIANCE_GENES,
    DISTRIBUTIONAL_DIRECTION,
    perfect_reference,
    aggregate,
    bimodality_coefficient,
    concordance,
    covariance_agreement,
    effective_dimension,
    gene_subset,
    log_variance_agreement,
    resampled_control,
    score_population,
    split_halves,
    variance_calibration,
)


# ------------------------------------------------------------------ variance


def test_log_variance_agreement_is_one_against_itself():
    rng = np.random.default_rng(0)
    population = rng.normal(size=(400, 30)) * rng.uniform(0.5, 4.0, size=30)
    assert log_variance_agreement(population, population) == pytest.approx(1.0)


def test_variance_calibration_is_zero_against_itself_and_log_two_at_four_times():
    rng = np.random.default_rng(1)
    population = rng.normal(size=(2000, 20))
    assert variance_calibration(population, population) == pytest.approx(0.0, abs=1e-12)
    # Doubling every value quadruples every variance, so the log ratio is log(4) on every gene.
    assert variance_calibration(population * 2.0, population) == pytest.approx(
        np.log(4.0), abs=1e-12
    )


def test_a_uniformly_overdispersed_model_still_scores_one_on_agreement():
    """The reason calibration is reported separately from agreement."""
    rng = np.random.default_rng(2)
    scales = rng.uniform(0.5, 5.0, size=40)
    observed = rng.normal(size=(500, 40)) * scales
    predicted = observed * 3.0
    assert log_variance_agreement(predicted, observed) == pytest.approx(1.0)
    assert variance_calibration(predicted, observed) == pytest.approx(np.log(9.0), abs=1e-9)


def test_variance_uses_the_unbiased_estimator_so_cell_count_is_not_read_as_dispersion():
    """A biased variance carries a systematic (n-1)/n factor, which differs between the sides.

    Stated analytically rather than on a sample, because on any one draw the sampling error can
    point either way and the test would pass or fail by luck. The point is the systematic part: at
    25 observed cells against 100 predicted — a real pairing in this project — the biased
    estimator builds in a 3.1% ratio that has nothing to do with dispersion, and ddof=1 removes
    exactly that.
    """
    observed_n, predicted_n = 25, 100
    systematic = ((observed_n - 1) / observed_n) / ((predicted_n - 1) / predicted_n)
    assert systematic == pytest.approx(0.9697, abs=1e-4)

    # And the estimator the module uses carries none of it: on data with a known variance of
    # exactly 1 per gene, both sides are unbiased whatever n is.
    rng = np.random.default_rng(3)
    few = rng.normal(size=(observed_n, 4000))
    many = rng.normal(size=(predicted_n, 4000))
    ratio = few.var(axis=0, ddof=1).mean() / many.var(axis=0, ddof=1).mean()
    assert ratio == pytest.approx(1.0, abs=0.02)


# ------------------------------------------------------------------ covariance


def test_covariance_agreement_is_one_against_itself():
    rng = np.random.default_rng(4)
    mixing = rng.normal(size=(12, 12))
    population = rng.normal(size=(600, 12)) @ mixing
    corr, ccc = covariance_agreement(population, population)
    assert corr == pytest.approx(1.0)
    assert ccc == pytest.approx(1.0)


def test_concordance_punishes_a_scale_error_where_correlation_does_not():
    left = np.array([1.0, 2.0, 3.0, 4.0])
    right = left * 10.0
    assert np.corrcoef(left, right)[0, 1] == pytest.approx(1.0)
    assert concordance(left, right) < 0.3


def test_concordance_is_one_for_identical_vectors():
    values = np.array([-2.0, 0.5, 1.0, 3.0])
    assert concordance(values, values) == pytest.approx(1.0)


def test_effective_dimension_counts_independent_directions():
    rng = np.random.default_rng(5)
    # Five genes, variance spread evenly: the participation ratio should be close to five.
    even = rng.normal(size=(20000, 5))
    assert effective_dimension(even) == pytest.approx(5.0, rel=0.05)
    # One shared direction copied into five columns: one.
    shared = rng.normal(size=(20000, 1)) @ np.ones((1, 5))
    assert effective_dimension(shared) == pytest.approx(1.0, rel=0.05)


def test_effective_dimension_falls_when_a_two_mode_response_is_smeared_to_its_mean():
    """The failure a mean metric cannot see, stated as a number."""
    rng = np.random.default_rng(6)
    escapers = rng.normal(0.0, 0.2, size=(300, 6))
    silenced = rng.normal(0.0, 0.2, size=(300, 6)) + np.array([3.0, 3.0, 3.0, 0.0, 0.0, 0.0])
    observed = np.vstack([escapers, silenced])
    smeared = rng.normal(0.0, 0.2, size=(600, 6)) + observed.mean(axis=0)
    assert effective_dimension(smeared) > effective_dimension(observed)


# ------------------------------------------------------------------ bimodality


def test_bimodality_coefficient_of_a_uniform_sample_is_five_ninths():
    """The one exactly known value, which is why Sarle's coefficient was chosen."""
    values = np.linspace(0.0, 1.0, 20001)
    assert bimodality_coefficient(values) == pytest.approx(5.0 / 9.0, abs=2e-3)


def test_bimodality_rises_for_two_modes_and_falls_for_one():
    rng = np.random.default_rng(7)
    unimodal = rng.normal(size=40000)
    bimodal = np.concatenate([rng.normal(-3.0, 0.4, 20000), rng.normal(3.0, 0.4, 20000)])
    assert bimodality_coefficient(unimodal) < 5.0 / 9.0
    assert bimodality_coefficient(bimodal) > 0.9


def test_bimodality_needs_four_values():
    assert np.isnan(bimodality_coefficient(np.array([1.0, 2.0, 3.0])))


def test_bimodality_is_nan_for_a_constant_gene():
    assert np.isnan(bimodality_coefficient(np.zeros(50)))


# ------------------------------------------------------------------ the controls


def test_split_halves_partition_the_cells_exactly_once():
    rng = np.random.default_rng(8)
    left, right = split_halves(101, rng)
    assert sorted(np.concatenate([left, right])) == list(range(101))
    assert set(left).isdisjoint(set(right))


def test_split_halves_refuses_a_population_too_small_for_a_covariance():
    with pytest.raises(ValueError, match="not an estimate"):
        split_halves(6, np.random.default_rng(9))


def test_resampled_control_carries_the_shift_and_the_controls_own_spread():
    rng = np.random.default_rng(10)
    control = rng.normal(size=(500, 8)) * np.array([1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0])
    shift = np.arange(8, dtype=np.float64)
    predicted = resampled_control(control, 500, shift, rng)
    assert predicted.mean(axis=0) == pytest.approx(control.mean(axis=0) + shift, abs=0.5)
    assert log_variance_agreement(predicted, control) == pytest.approx(1.0, abs=0.02)


# ------------------------------------------------------- the trap this module is built around


def _bimodal_world(seed: int = 11, n_genes: int = 24, n_cells: int = 400):
    """A perturbation whose response is two modes, and controls that are not.

    The perturbation changes the covariance structure, not only the mean: the silenced cells move
    together on the affected genes, which is a correlation the control population does not have.
    """
    rng = np.random.default_rng(seed)
    base_scale = rng.uniform(0.5, 1.5, size=n_genes)

    # The control cells carry REAL co-expression structure — three shared programmes across the
    # genes — not independent noise. This matters more than it looks: with an independent control
    # the off-diagonal covariance is pure noise, the resampled-control arm scores ~0 on raw
    # covariance agreement, and the test below would "pass" by measuring nothing. Real control
    # cells are strongly correlated, which is exactly why a predictor that copies them scores well
    # on the raw metric and why the delta form is needed.
    loadings = rng.normal(size=(3, n_genes))

    def _cells(count: int) -> np.ndarray:
        programmes = rng.normal(size=(count, 3)) @ loadings
        return (programmes + rng.normal(size=(count, n_genes))) * base_scale

    control = _cells(n_cells)

    affected = np.zeros(n_genes)
    affected[:6] = 2.5
    silenced = _cells(n_cells // 2)
    silenced += affected + rng.normal(size=(n_cells // 2, 1)) * affected
    escapers = _cells(n_cells - n_cells // 2)
    observed = np.vstack([silenced, escapers])
    rng.shuffle(observed)
    return rng, control, observed, affected


def test_a_resampled_control_arm_scores_well_on_raw_covariance_and_zero_on_delta():
    """THE central test. Raw covariance agreement cannot tell an uninformed arm from a good one.

    This is the distributional analogue of delta Pearson scoring 0.64 for a constant on HCT116, and
    it is why the delta forms are the ones to report.
    """
    rng, control, observed, _ = _bimodal_world()
    shift = observed.mean(axis=0) - control.mean(axis=0)
    uninformed = resampled_control(control, observed.shape[0], shift, rng)

    scored = score_population(uninformed, observed, control)

    assert scored["cov_corr"] > 0.5, "raw agreement should flatter this arm"
    assert abs(scored["delta_cov_corr"]) < 0.15
    assert abs(scored["delta_var_log_pearson"]) < 0.15


def test_the_real_distribution_beats_the_resampled_control_on_the_delta_metrics():
    """And the positive control must be separated from it, or the metrics resolve nothing."""
    rng, control, observed, _ = _bimodal_world()
    truth_index, duplicate_index = split_halves(observed.shape[0], rng)
    duplicate = observed[duplicate_index]
    truth = observed[truth_index]

    shift = truth.mean(axis=0) - control.mean(axis=0)
    uninformed = resampled_control(control, truth.shape[0], shift, rng)

    positive = score_population(duplicate, truth, control)
    negative = score_population(uninformed, truth, control)

    assert positive["delta_cov_corr"] > negative["delta_cov_corr"]
    assert positive["bimodality_mae"] < negative["bimodality_mae"]


def test_the_mean_is_identical_while_the_distribution_is_not():
    """The whole argument for this module, as an assertion.

    An arm that matches the mean exactly is unimprovable on every mean metric this project
    reports, and still wrong about the population. Checked on the delta metrics, which are the
    ones that read zero for it, rather than on the bimodality error, whose absolute size depends
    on how bimodal the synthetic world happens to be.
    """
    rng, control, observed, _ = _bimodal_world()
    shift = observed.mean(axis=0) - control.mean(axis=0)
    uninformed = resampled_control(control, 20000, shift, rng)

    assert uninformed.mean(axis=0) == pytest.approx(observed.mean(axis=0), abs=0.08)

    scored = score_population(uninformed, observed, control)
    perfect = perfect_reference(observed, control)
    for metric in ("delta_cov_corr", "delta_cov_ccc", "delta_var_log_pearson"):
        assert abs(scored[metric]) < 0.25 * perfect[metric], metric


def test_the_distributional_metrics_have_a_measurable_dynamic_range_on_a_clean_world():
    """A sanity check on the machinery, not a claim about our data.

    If the metrics could not resolve a two-mode response from a resampled control even on
    synthetic data where the difference is large and the cells are plentiful, they would be
    useless on real data and there would be no point measuring them there.
    """
    rng, control, observed, _ = _bimodal_world(n_cells=800)
    truth_index, duplicate_index = split_halves(observed.shape[0], rng)
    truth = observed[truth_index]
    shift = truth.mean(axis=0) - control.mean(axis=0)

    positive = score_population(observed[duplicate_index], truth, control)
    negative = score_population(
        resampled_control(control, truth.shape[0], shift, rng), truth, control
    )

    reference = perfect_reference(truth, control)
    for metric in ("delta_cov_corr", "delta_cov_ccc", "delta_var_log_pearson"):
        higher, tabled = DISTRIBUTIONAL_DIRECTION[metric]
        assert tabled is None, "a delta metric must not carry a tabled perfect value"
        drf = dynamic_range_fraction(
            positive[metric], negative[metric], reference[metric], higher
        )
        assert drf > 0.7, f"{metric} resolves only {drf:.3f} of its range on clean data"


# ------------------------------------------------------------------ housekeeping


def test_a_tabled_perfect_value_of_one_would_understate_the_delta_metrics_sevenfold():
    """The bug this cost, pinned so it cannot come back.

    Reading 1.0 out of the table instead of measuring the ceiling made every delta metric's
    dynamic range read about 0.14 where the true figure was 0.97 — the metrics would have been
    reported as nearly blind when they were nearly perfect.
    """
    rng, control, observed, _ = _bimodal_world(n_cells=2000)
    truth_index, duplicate_index = split_halves(observed.shape[0], rng)
    truth = observed[truth_index]
    shift = truth.mean(axis=0) - control.mean(axis=0)

    positive = score_population(observed[duplicate_index], truth, control)
    negative = score_population(
        resampled_control(control, truth.shape[0], shift, rng), truth, control
    )
    measured = perfect_reference(truth, control)["delta_cov_corr"]

    naive = dynamic_range_fraction(
        positive["delta_cov_corr"], negative["delta_cov_corr"], 1.0, True
    )
    honest = dynamic_range_fraction(
        positive["delta_cov_corr"], negative["delta_cov_corr"], measured, True
    )
    assert measured < 0.3, "the ceiling on a delta metric is nowhere near 1"
    assert honest > 5 * naive


def test_every_metric_has_a_direction_and_a_perfect_value():
    rng, control, observed, _ = _bimodal_world()
    scored = score_population(observed, observed, control)
    for metric in scored:
        if metric.startswith("n_"):
            continue
        assert metric in DISTRIBUTIONAL_DIRECTION, f"{metric} has no direction"


def test_the_delta_metrics_are_all_declared_as_such():
    for metric in DISTRIBUTIONAL_DIRECTION:
        if metric.startswith("delta_"):
            assert metric in DELTA_REFERENCED


def test_gene_subset_takes_the_heaviest_genes_and_refuses_a_mismatched_axis():
    weights = np.array([0.0, 5.0, 1.0, 9.0, 2.0])
    assert sorted(gene_subset(weights, 5, top_n=2)) == [1, 3]
    assert sorted(gene_subset(None, 5, top_n=3)) == [0, 1, 2]
    with pytest.raises(ValueError, match="weights cover"):
        gene_subset(weights, 4, top_n=2)
    with pytest.raises(ValueError, match="either top_n or n_cells"):
        gene_subset(weights, 5)


def test_the_gene_count_follows_the_cell_count_rather_than_being_fixed():
    """The measured constraint, as a rule.

    Ten cells per gene, floored at 5 and capped at 40. A fixed count would report the covariance
    metrics as blind at low depth when they are only mis-specified: on synthetic two-mode data,
    scoring 60 genes from 100 cells gives a dynamic range of 0.06 where 10 genes gives 0.76.
    """
    weights = np.arange(4000, dtype=np.float64)
    assert gene_subset(weights, 4000, n_cells=25).size == 5
    assert gene_subset(weights, 4000, n_cells=200).size == 20
    assert gene_subset(weights, 4000, n_cells=4000).size == MAX_COVARIANCE_GENES
    assert CELLS_PER_GENE == 10


def test_score_population_refuses_disagreeing_gene_axes():
    with pytest.raises(ValueError, match="gene axes disagree"):
        score_population(np.zeros((10, 4)), np.zeros((10, 5)), np.zeros((10, 4)))


def test_aggregate_ignores_nan_and_counts_what_contributed():
    rows = [{"cov_corr": 1.0}, {"cov_corr": float("nan")}, {"cov_corr": 0.0}]
    summary = aggregate(rows)
    assert summary["cov_corr"] == pytest.approx(0.5)
    assert summary["n_cov_corr"] == 2.0
