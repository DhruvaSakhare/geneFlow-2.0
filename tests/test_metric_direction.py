"""Tests that pin which way each metric runs.

A sign flip is the change that passes every existing test while inverting every conclusion. The
existing metric tests check values against hand-computed expectations, which a consistent flip
satisfies just as well as the original, so these tests assert *direction* instead: a deliberately
perfect prediction must score near the top of the range, and a deliberately uninformative one must
score at chance.

They are written against known-good and known-useless inputs rather than against numbers, so they
survive any reformulation that keeps the orientation and fail any that does not.
"""

from __future__ import annotations

import numpy as np
import pytest

from geneflow.evaluation.metrics import (
    check_metric_convention,
    perturbation_discrimination,
    perturbation_discrimination_score,
    population_wasserstein,
    score_populations,
    wasserstein_similarity,
)


def _effects(n_genes: int = 12, n_features: int = 40, seed: int = 0):
    """Distinct, well-separated effect vectors, so ranking is unambiguous."""
    rng = np.random.default_rng(seed)
    return {f"G{i}": rng.normal(size=n_features) for i in range(n_genes)}


def test_a_perfect_prediction_scores_near_one() -> None:
    """Predicting each effect exactly must rank the correct gene first every time."""
    observed = _effects()
    assert perturbation_discrimination_score(dict(observed), observed) == pytest.approx(1.0)


def test_a_shuffled_prediction_scores_near_chance() -> None:
    """Predicting the right effects against the wrong genes must land at chance, not at zero.

    Chance is 0.5 and stays 0.5 under the flip, because the rank is symmetric about it. Averaged
    over enough genes a derangement is uninformative rather than adversarial.
    """
    observed = _effects(n_genes=60, seed=1)
    genes = sorted(observed)
    rolled = {gene: observed[genes[(i + 1) % len(genes)]] for i, gene in enumerate(genes)}
    assert perturbation_discrimination_score(rolled, observed) == pytest.approx(0.5, abs=0.12)


def test_the_worst_possible_prediction_scores_near_zero() -> None:
    """The far end of the range, so the test suite pins both ends rather than one.

    Each gene is predicted as the effect furthest from its own, which should rank the correct
    answer last and therefore score near 0 in this convention.
    """
    observed = _effects(n_genes=24, seed=2)
    genes = sorted(observed)
    matrix = np.stack([observed[g] for g in genes])
    worst = {}
    for i, gene in enumerate(genes):
        distances = np.abs(matrix - matrix[i]).sum(axis=1)
        worst[gene] = matrix[int(np.argmax(distances))]
    score = perturbation_discrimination_score(worst, observed)
    assert score < 0.25, f"a deliberately worst prediction scored {score}, which is not near zero"


def test_the_score_is_one_minus_the_rank_and_they_disagree_about_direction() -> None:
    """The two must be mirror images, and must NOT be interchangeable in a table.

    If a refactor ever made these equal, both conventions would be live at once and no reader
    could tell which a number came from.
    """
    observed = _effects(n_genes=20, seed=3)
    genes = sorted(observed)
    rolled = {gene: observed[genes[(i + 1) % len(genes)]] for i, gene in enumerate(genes)}

    rank = perturbation_discrimination(rolled, observed)
    score = perturbation_discrimination_score(rolled, observed)
    assert score == pytest.approx(1.0 - rank)


def test_wasserstein_similarity_rises_as_distance_falls() -> None:
    """Monotone decreasing in the distance, and bounded by 1 at coincidence."""
    assert wasserstein_similarity(0.0) == pytest.approx(1.0)
    values = [wasserstein_similarity(d) for d in (0.0, 0.05, 0.5, 5.0)]
    assert values == sorted(values, reverse=True)
    assert all(0.0 < v <= 1.0 for v in values)


def test_wasserstein_similarity_refuses_a_negative_distance() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        wasserstein_similarity(-0.1)


def test_score_populations_reports_the_similarity_and_not_the_raw_distance() -> None:
    """No lower-is-better column survives in the reported set.

    The distance is not lost: 1/(1+d) is invertible, so d = 1/s - 1 recovers it exactly. Keeping
    it in the report would reinstate the one column that runs the other way, which is what this
    convention exists to remove.
    """
    rng = np.random.default_rng(0)
    control = rng.normal(size=(40, 15))
    observed = control + 1.0
    scores = score_populations(observed.copy(), observed, control)

    assert "wasserstein_similarity" in scores
    assert "wasserstein_distance" not in scores
    assert scores["wasserstein_similarity"] > 0.9

    # And the distance really is recoverable from what is reported.
    recovered = 1.0 / scores["wasserstein_similarity"] - 1.0
    assert recovered == pytest.approx(
        population_wasserstein(observed.copy(), observed, seed=0), abs=1e-9
    )


def test_every_reported_metric_is_higher_is_better() -> None:
    """The property Dhruva asked for, asserted rather than assumed.

    A better prediction must score at least as high on every key `score_populations` reports. The
    guard is the loop: a metric added later in the wrong orientation fails here without anyone
    having to remember this convention exists.
    """
    rng = np.random.default_rng(0)
    control = rng.normal(size=(60, 20))
    # The effect has to VARY across genes. A uniform shift gives every gene the same delta, so
    # delta_pearson correlates two constant vectors and returns noise for any prediction -- which
    # made an earlier version of this fixture fail for a reason that had nothing to do with
    # orientation.
    effect = rng.normal(scale=2.0, size=20)
    observed = control + effect
    good = observed + rng.normal(scale=0.05, size=observed.shape)
    poor = control + rng.normal(scale=0.05, size=observed.shape)

    genes = [f"G{i}" for i in range(20)]
    better = score_populations(good, observed, control, gene_names=genes)
    worse = score_populations(poor, observed, control, gene_names=genes)

    for key, value in better.items():
        assert value >= worse[key] - 1e-9, (
            f"{key} scored {value} for the better prediction and {worse[key]} for the worse one, "
            "so it is not oriented higher-is-better"
        )


def test_the_scorer_refuses_a_results_file_in_the_old_convention() -> None:
    """A stale file must fail loudly rather than read as current.

    0.477 and 0.523 are both plausible discriminations, so nothing about the number itself says
    which convention produced it.
    """
    with pytest.raises(ValueError, match="discrimination -> pert_discrimination"):
        check_metric_convention({"discrimination": 0.477, "delta_pearson": 0.57}, "old.json")


def test_the_refusal_names_every_stale_key_at_once() -> None:
    with pytest.raises(ValueError) as caught:
        check_metric_convention({"discrimination": 0.47, "wasserstein": 0.08}, "old.json")
    message = str(caught.value)
    assert "discrimination -> pert_discrimination" in message
    assert "wasserstein -> wasserstein_similarity" in message


def test_a_current_results_mapping_passes() -> None:
    """The check must not reject the convention it exists to enforce."""
    check_metric_convention(
        {"pert_discrimination": 0.523, "wasserstein_similarity": 0.93, "delta_pearson": 0.57}
    )
