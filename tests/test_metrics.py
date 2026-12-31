"""The in-process screening metrics.

These tests pin the properties the metrics are relied on for — that a perfect prediction scores
perfectly, that a control-copying prediction does not, and that discrimination sits at chance when
the prediction carries no perturbation-specific signal. They are not a check against cell-eval2's
definitions, which is a separate problem (see ``CELL_EVAL_UNVERIFIED``).
"""

from __future__ import annotations

import numpy as np
import pytest

from geneflow.evaluation.metrics import (
    delta_correlation,
    differential_expression_overlap,
    perturbation_discrimination,
    population_wasserstein,
    score_populations,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def test_wasserstein_is_zero_for_the_same_population(rng: np.random.Generator) -> None:
    cells = rng.normal(size=(200, 12))
    assert population_wasserstein(cells, cells) == pytest.approx(0.0, abs=1e-9)


def test_wasserstein_grows_with_the_shift(rng: np.random.Generator) -> None:
    observed = rng.normal(size=(300, 12))
    near = observed + 0.5
    far = observed + 3.0
    assert population_wasserstein(near, observed) < population_wasserstein(far, observed)


def test_wasserstein_handles_unequal_population_sizes(rng: np.random.Generator) -> None:
    """A predicted population need not have as many cells as the observed one."""
    observed = rng.normal(size=(97, 8))
    predicted = rng.normal(size=(1000, 8))
    assert population_wasserstein(predicted, observed) < 1.0


def test_wasserstein_rejects_a_feature_mismatch(rng: np.random.Generator) -> None:
    with pytest.raises(ValueError, match="feature count"):
        population_wasserstein(rng.normal(size=(10, 5)), rng.normal(size=(10, 6)))


def test_delta_correlation_is_one_for_a_perfect_effect(rng: np.random.Generator) -> None:
    control = rng.normal(size=(50, 30))
    effect = rng.normal(size=30) * 2.0
    perturbed = control + effect
    assert delta_correlation(perturbed, perturbed, control) == pytest.approx(1.0)


def test_delta_correlation_is_nan_when_the_prediction_copies_the_control() -> None:
    """A flat effect has no direction to correlate, and nan says so rather than scoring zero."""
    control = np.ones((20, 10))
    observed = control + np.linspace(-1, 1, 10)
    assert np.isnan(delta_correlation(control, observed, control))


def test_delta_correlation_is_negative_for_a_reversed_effect(
    rng: np.random.Generator,
) -> None:
    control = rng.normal(size=(40, 25))
    effect = rng.normal(size=25)
    assert delta_correlation(control - effect, control + effect, control) == pytest.approx(
        -1.0
    )


def test_spearman_ignores_a_monotone_rescaling(rng: np.random.Generator) -> None:
    control = np.zeros((10, 40))
    observed = np.tile(rng.normal(size=40), (10, 1))
    predicted = np.sign(observed) * np.abs(observed) ** 3
    assert delta_correlation(predicted, observed, control, method="spearman") == pytest.approx(
        1.0
    )


def test_de_overlap_is_perfect_for_the_same_effect(rng: np.random.Generator) -> None:
    control = rng.normal(size=(30, 50))
    perturbed = control + rng.normal(size=50) * 3
    names = [f"g{i}" for i in range(50)]
    scores = differential_expression_overlap(perturbed, perturbed, control, names, top_k=10)
    assert scores == {"precision": 1.0, "recall": 1.0, "jaccard": 1.0}


def test_de_overlap_counts_a_sign_flip_as_a_miss() -> None:
    """Moving the right genes the wrong way is wrong, and the signed overlap has to see it."""
    control = np.zeros((5, 6))
    effect = np.array([5.0, -4.0, 3.0, 0.1, 0.0, 0.0])
    observed = np.tile(effect, (5, 1))
    predicted = np.tile(-effect, (5, 1))
    names = [f"g{i}" for i in range(6)]

    signed = differential_expression_overlap(predicted, observed, control, names, top_k=3)
    unsigned = differential_expression_overlap(
        predicted, observed, control, names, top_k=3, signed=False
    )
    assert signed["jaccard"] == 0.0
    assert unsigned["jaccard"] == 1.0


def test_de_overlap_rejects_a_name_mismatch(rng: np.random.Generator) -> None:
    cells = rng.normal(size=(5, 4))
    with pytest.raises(ValueError, match="gene names"):
        differential_expression_overlap(cells, cells, cells, ["a", "b"], top_k=2)


def test_discrimination_is_zero_when_every_prediction_is_exact(
    rng: np.random.Generator,
) -> None:
    observed = {f"g{i}": rng.normal(size=20) for i in range(8)}
    assert perturbation_discrimination(observed, observed) == pytest.approx(0.0)


def test_discrimination_is_chance_for_a_shared_stress_response() -> None:
    """The failure the metric exists to catch: one generic effect predicted for every gene.

    Every observed effect is then equidistant from the prediction, so the score is the tie-broken
    middle — chance — however well the population itself might match.
    """
    rng = np.random.default_rng(1)
    observed = {f"g{i}": rng.normal(size=16) for i in range(10)}
    shared = np.mean(list(observed.values()), axis=0)
    predicted = {gene: shared for gene in observed}
    assert perturbation_discrimination(predicted, observed) == pytest.approx(0.5, abs=0.2)


def test_discrimination_is_worst_when_every_prediction_is_another_gene() -> None:
    observed = {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 1.0])}
    predicted = {"a": np.array([0.0, 1.0]), "b": np.array([1.0, 0.0])}
    assert perturbation_discrimination(predicted, observed) == pytest.approx(1.0)


def test_discrimination_needs_something_to_discriminate_against() -> None:
    one = {"a": np.array([1.0, 2.0])}
    with pytest.raises(ValueError, match="at least two"):
        perturbation_discrimination(one, one)


def test_discrimination_reports_a_missing_observation() -> None:
    with pytest.raises(KeyError, match="no observed effect"):
        perturbation_discrimination(
            {"a": np.zeros(3), "c": np.zeros(3)},
            {"a": np.zeros(3), "b": np.ones(3)},
        )


def test_score_populations_collects_the_per_perturbation_metrics(
    rng: np.random.Generator,
) -> None:
    control = rng.normal(size=(40, 15))
    perturbed = control + rng.normal(size=15)
    names = [f"g{i}" for i in range(15)]
    scores = score_populations(perturbed, perturbed, control, gene_names=names, top_k=5)
    assert set(scores) == {
        "wasserstein_similarity",
        "delta_pearson",
        "delta_spearman",
        "de_jaccard_top5",
        "de_precision_top5",
    }
    assert scores["delta_pearson"] == pytest.approx(1.0)
    assert scores["de_jaccard_top5"] == pytest.approx(1.0)
