"""The calibrated metrics of Miller et al. 2025, checked against answers known in advance.

Every metric here is new to the project and each one will be used to restate numbers that are
already written down, so each is pinned twice: once against a case whose value can be worked out
by hand or from an independent implementation, and once against a property that would break if the
metric were wired up the wrong way round.

The DRF tests are the ones that matter most. DRF is a ratio of differences between three numbers,
and a sign error in it would invert the conclusion of the whole exercise while still producing
values in a plausible range.
"""

from __future__ import annotations

import numpy as np
import pytest

from geneflow.evaluation.calibrated import (
    METRIC_DIRECTION,
    benjamini_hochberg,
    deg_mask,
    deg_weights,
    dynamic_range_fraction,
    interpolated_duplicate,
    mean_baseline,
    normalized_inverse_rank,
    pearson,
    score_profile,
    technical_duplicate_split,
    weighted_r2,
    wmae,
    wmse,
)


# ----------------------------------------------------------------------------------- weights


def test_deg_weights_are_squared_min_max_normalised():
    """Known answer: scores 0, 1, 2, 4 give |s| scaled to [0,1] then squared."""
    weights = deg_weights(np.array([0.0, 1.0, 2.0, 4.0]))
    np.testing.assert_allclose(weights, [0.0, 0.0625, 0.25, 1.0])


def test_deg_weights_use_absolute_value_so_direction_does_not_matter():
    """A gene driven down is as differentially expressed as one driven up."""
    up = deg_weights(np.array([0.0, 2.0, 4.0]))
    down = deg_weights(np.array([0.0, -2.0, -4.0]))
    np.testing.assert_allclose(up, down)


def test_deg_weights_squaring_concentrates_mass_on_the_top_genes():
    """The point of squaring, stated as a test rather than a comment.

    With one strongly moved gene among a hundred quiet ones, squaring must give that gene a far
    larger share of the total weight than linear normalisation would.
    """
    scores = np.concatenate([np.linspace(0.0, 2.0, 100), [5.0]])
    squared = deg_weights(scores)
    linear = np.abs(scores) - np.abs(scores).min()
    linear = linear / linear.max()
    assert squared[-1] / squared.sum() > 3 * (linear[-1] / linear.sum())


def test_degenerate_scores_give_zero_weights_rather_than_uniform_ones():
    weights = deg_weights(np.full(10, 3.0))
    assert np.all(weights == 0.0)
    with pytest.raises(ValueError, match="weights sum to zero"):
        wmse(np.zeros(10), np.ones(10), weights)


def test_benjamini_hochberg_matches_a_worked_example():
    """Four p-values, n=4: adjusted = min over the step-up sequence, monotone."""
    adjusted = benjamini_hochberg(np.array([0.01, 0.02, 0.03, 0.04]))
    np.testing.assert_allclose(adjusted, [0.04, 0.04, 0.04, 0.04])


def test_benjamini_hochberg_leaves_a_uniform_null_mostly_unadjusted_at_one():
    rng = np.random.default_rng(0)
    adjusted = benjamini_hochberg(rng.uniform(size=5000))
    assert adjusted.min() > 0.1  # nothing significant under the null
    assert np.all(np.diff(adjusted[np.argsort(adjusted)]) >= -1e-12)


def test_deg_mask_takes_the_top_n_by_significance():
    pvalues = np.array([0.9, 0.001, 0.5, 0.01, 0.2])
    mask = deg_mask(pvalues, top_n=2)
    assert mask.tolist() == [False, True, False, True, False]


# ----------------------------------------------------------------------------------- WMSE


def test_wmse_equals_mse_under_uniform_weights():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=50), rng.normal(size=50)
    assert wmse(a, b, np.ones(50)) == pytest.approx(float(np.mean((a - b) ** 2)))
    assert wmae(a, b, np.ones(50)) == pytest.approx(float(np.mean(np.abs(a - b))))


def test_wmse_is_scale_free_in_the_weights():
    """Doubling every weight must not change the score; only the relative weighting counts."""
    rng = np.random.default_rng(1)
    a, b, w = rng.normal(size=20), rng.normal(size=20), rng.uniform(size=20)
    assert wmse(a, b, w) == pytest.approx(wmse(a, b, 7.5 * w))


def test_wmse_ignores_error_on_zero_weighted_genes():
    """The direct statement of what WMSE is for: an error on a gene nothing happened to is free."""
    weights = np.array([1.0, 0.0, 0.0])
    truth = np.array([1.0, 1.0, 1.0])
    quiet_genes_wrong = np.array([1.0, 99.0, -99.0])
    assert wmse(quiet_genes_wrong, truth, weights) == pytest.approx(0.0)


def test_wmse_matches_the_authors_formula_on_a_worked_example():
    """weights 1,3 normalised to .25,.75 against errors 2 and 4: .25*4 + .75*16 = 13."""
    assert wmse(np.array([3.0, 5.0]), np.array([1.0, 1.0]), np.array([1.0, 3.0])) == 13.0


def test_wmse_never_touches_the_control_pool():
    """Why it is immune to the artefact that collapsed our floor, as an executable statement.

    ``score_profile`` is given two different control means; WMSE and MSE must be identical across
    them while the control-referenced correlation moves.
    """
    rng = np.random.default_rng(2)
    truth = rng.normal(size=200)
    predicted = truth + rng.normal(scale=0.3, size=200)
    weights = deg_weights(rng.normal(size=200))
    perturbed_mean = rng.normal(size=200)

    sharp = rng.normal(scale=0.01, size=200)
    noisy = sharp + rng.normal(scale=2.0, size=200)
    first = score_profile(predicted, truth, sharp, perturbed_mean, weights)
    second = score_profile(predicted, truth, noisy, perturbed_mean, weights)

    assert first["wmse"] == pytest.approx(second["wmse"])
    assert first["mse"] == pytest.approx(second["mse"])
    assert first["pearson_deltactrl"] != pytest.approx(second["pearson_deltactrl"])


# ----------------------------------------------------------------------------------- R2


def test_weighted_r2_matches_sklearn():
    """The authors call sklearn; we do the arithmetic ourselves, so they must agree."""
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(3)
    truth = rng.normal(size=80)
    predicted = truth * 0.8 + rng.normal(scale=0.2, size=80)
    weights = rng.uniform(size=80)
    assert weighted_r2(truth, predicted, weights) == pytest.approx(
        max(sklearn_metrics.r2_score(truth, predicted, sample_weight=weights), -1.0)
    )
    assert weighted_r2(truth, predicted) == pytest.approx(
        max(sklearn_metrics.r2_score(truth, predicted), -1.0)
    )


def test_r2_is_one_for_a_perfect_prediction_and_zero_for_the_mean():
    rng = np.random.default_rng(4)
    truth = rng.normal(size=60)
    assert weighted_r2(truth, truth) == pytest.approx(1.0)
    assert weighted_r2(truth, np.full(60, truth.mean())) == pytest.approx(0.0, abs=1e-12)


def test_r2_punishes_a_wrong_scale_where_pearson_does_not():
    """The reason R2 is harder to satisfy than a correlation, which is the point of including it."""
    rng = np.random.default_rng(5)
    truth = rng.normal(size=100)
    halved = truth * 0.5
    assert pearson(truth, halved) == pytest.approx(1.0)
    assert weighted_r2(truth, halved) < 0.8


def test_r2_is_floored_rather_than_unbounded_below():
    truth = np.array([0.0, 1.0, 2.0, 3.0])
    assert weighted_r2(truth, truth * -50) == -1.0


def test_r2_is_nan_where_the_truth_has_no_variance():
    assert np.isnan(weighted_r2(np.ones(10), np.arange(10.0)))


# ----------------------------------------------------------------------------------- NIR


def test_nir_is_one_when_every_prediction_is_its_own_truth():
    rng = np.random.default_rng(6)
    truth = {f"G{i}": rng.normal(size=30) for i in range(8)}
    scores = normalized_inverse_rank(dict(truth), truth)
    assert all(value == 1.0 for value in scores.values())


def test_nir_is_zero_when_two_predictions_are_swapped():
    """Each prediction sits exactly on the other's truth, so neither is nearest to its own."""
    rng = np.random.default_rng(7)
    truth = {"A": rng.normal(size=40), "B": rng.normal(size=40)}
    swapped = {"A": truth["B"], "B": truth["A"]}
    assert normalized_inverse_rank(swapped, truth) == {"A": 0.0, "B": 0.0}


def test_nir_falls_below_one_when_a_prediction_lands_on_the_wrong_truth():
    """A shuffle cannot score perfectly: every prediction is at distance zero from a wrong gene."""
    rng = np.random.default_rng(17)
    genes = [f"G{i}" for i in range(6)]
    truth = {gene: rng.normal(scale=5.0, size=40) for gene in genes}
    shuffled = {genes[i]: truth[genes[(i + 1) % len(genes)]] for i in range(len(genes))}
    scores = normalized_inverse_rank(shuffled, truth)
    assert max(scores.values()) <= (len(genes) - 2) / (len(genes) - 1)


def test_nir_is_near_chance_for_predictions_unrelated_to_the_truth():
    rng = np.random.default_rng(8)
    genes = [f"G{i}" for i in range(60)]
    truth = {gene: rng.normal(size=50) for gene in genes}
    noise = {gene: rng.normal(size=50) for gene in genes}
    mean = float(np.mean(list(normalized_inverse_rank(noise, truth).values())))
    assert 0.35 < mean < 0.65


def test_nir_is_unchanged_by_subtracting_a_shared_control_under_euclidean():
    """Why NIR on profiles and our discrimination on effects rank identically.

    Both are documented as agreeing under a Euclidean distance; if that ever stopped being true,
    the two numbers could not be read beside each other.
    """
    rng = np.random.default_rng(9)
    genes = [f"G{i}" for i in range(10)]
    truth = {gene: rng.normal(size=25) for gene in genes}
    predicted = {gene: truth[gene] + rng.normal(scale=0.5, size=25) for gene in genes}
    control = rng.normal(scale=3.0, size=25)
    on_profiles = normalized_inverse_rank(predicted, truth)
    on_effects = normalized_inverse_rank(
        {g: v - control for g, v in predicted.items()},
        {g: v - control for g, v in truth.items()},
    )
    assert on_profiles == on_effects


def test_nir_needs_at_least_two_perturbations():
    with pytest.raises(ValueError, match="at least two"):
        normalized_inverse_rank({"A": np.zeros(3)}, {"A": np.zeros(3)})


# ----------------------------------------------------------------------------------- controls


def test_technical_duplicate_split_is_a_partition_with_the_extra_cell_in_the_truth_half():
    rng = np.random.default_rng(10)
    truth, duplicate = technical_duplicate_split(9, rng)
    assert sorted(np.concatenate([truth, duplicate]).tolist()) == list(range(9))
    assert len(truth) == 5 and len(duplicate) == 4


def test_technical_duplicate_split_refuses_a_population_too_small_to_halve():
    with pytest.raises(ValueError, match="at least two cells a side"):
        technical_duplicate_split(3, np.random.default_rng(0))


def test_interpolated_duplicate_takes_the_duplicate_where_significant_and_the_mean_where_not():
    duplicate = np.array([10.0, 10.0, 10.0])
    mean = np.array([0.0, 0.0, 0.0])
    blended = interpolated_duplicate(duplicate, mean, np.array([0.0, 1.0, 0.5]))
    np.testing.assert_allclose(blended, [10.0, 0.0, 5.0])


def test_mean_baseline_weights_perturbations_equally_not_cells():
    """An average of averages, so a deep perturbation cannot define the baseline."""
    profiles = [np.zeros(4), np.full(4, 4.0)]
    np.testing.assert_allclose(mean_baseline(profiles), np.full(4, 2.0))


# ----------------------------------------------------------------------------------- DRF


def test_drf_is_one_when_the_positive_control_is_perfect():
    assert dynamic_range_fraction(1.0, 0.2, 1.0, higher_better=True) == pytest.approx(1.0, abs=1e-5)
    assert dynamic_range_fraction(0.0, 0.5, 0.0, higher_better=False) == pytest.approx(1.0, abs=1e-5)


def test_drf_is_zero_when_the_two_controls_score_the_same():
    """The case the whole paper is about: a metric that cannot tell them apart."""
    assert dynamic_range_fraction(0.3, 0.3, 1.0, higher_better=True) == pytest.approx(0.0)
    assert dynamic_range_fraction(0.7, 0.7, 0.0, higher_better=False) == pytest.approx(0.0)


def test_drf_is_a_half_when_the_positive_control_covers_half_the_gap():
    assert dynamic_range_fraction(0.5, 0.0, 1.0, higher_better=True) == pytest.approx(0.5, abs=1e-5)
    assert dynamic_range_fraction(0.5, 1.0, 0.0, higher_better=False) == pytest.approx(0.5, abs=1e-5)


def test_drf_is_negative_when_the_positive_control_loses_to_the_negative_one():
    """The pathology the authors found for MSE on weakly perturbed data."""
    assert dynamic_range_fraction(0.1, 0.4, 1.0, higher_better=True) < 0
    assert dynamic_range_fraction(0.9, 0.4, 0.0, higher_better=False) < 0


def test_drf_direction_is_not_symmetric_under_a_flipped_flag():
    """A sign error in the direction flag must be visible, not merely produce another plausible
    number. Reading a higher-is-better metric as lower-is-better has to change the answer."""
    correct = dynamic_range_fraction(0.8, 0.2, 1.0, higher_better=True)
    with pytest.raises(ValueError, match="past the perfect value"):
        dynamic_range_fraction(0.8, 0.2, 1.0, higher_better=False)
    assert correct > 0


def test_drf_is_clipped_to_the_unit_range():
    assert dynamic_range_fraction(2.0, 0.0, 1.0, higher_better=True) == 1.0
    assert dynamic_range_fraction(-5.0, 0.0, 1.0, higher_better=True) == -1.0


def test_every_metric_has_a_direction_and_a_perfect_value():
    """A metric that reaches a DRF table without an entry here would be silently dropped."""
    rng = np.random.default_rng(11)
    produced = set(
        score_profile(
            rng.normal(size=20),
            rng.normal(size=20),
            rng.normal(size=20),
            rng.normal(size=20),
            deg_weights(rng.normal(size=20)),
            degs=np.array([True] * 10 + [False] * 10),
        )
    )
    produced.add("nir")
    assert produced <= set(METRIC_DIRECTION), sorted(produced - set(METRIC_DIRECTION))
