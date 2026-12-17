"""Metrics for predicted perturbation responses.

Three things are worth measuring and they disagree often enough to be reported together:

* whether the predicted *population* matches the observed one (Wasserstein, MMD);
* whether the predicted *effect* — perturbed minus control — points the right way
  (delta correlation, DE overlap);
* whether the prediction is specific to the perturbation rather than a generic stress response
  (perturbation discrimination). This is the one that matters most here, since the poster's
  finding is precisely that transfer carries perturbation-specific signal.
"""

from __future__ import annotations

import numpy as np


def population_wasserstein(
    predicted: np.ndarray,
    observed: np.ndarray,
    n_projections: int = 256,
    seed: int = 0,
) -> float:
    """Sliced Wasserstein-2 distance between two cell populations.

    Args:
        predicted: Shape ``(n_pred, n_features)``.
        observed: Shape ``(n_obs, n_features)``; need not match ``n_pred``.
        n_projections: Random 1-D projections to average over.
        seed: Seed for the projections.
    """
    raise NotImplementedError


def delta_correlation(
    predicted: np.ndarray,
    observed: np.ndarray,
    control: np.ndarray,
    method: str = "pearson",
) -> float:
    """Correlation between predicted and observed mean effect vectors.

    The effect is the mean perturbed profile minus the mean control profile. Correlating effects
    rather than profiles removes the cell line's baseline, which otherwise dominates and makes a
    model that merely reproduces the control look good.
    """
    raise NotImplementedError


def differential_expression_overlap(
    predicted: np.ndarray,
    observed: np.ndarray,
    control: np.ndarray,
    gene_names: list[str],
    top_k: int = 100,
) -> dict[str, float]:
    """Overlap between the predicted and observed top differentially expressed genes.

    Returns:
        ``{"precision": ..., "recall": ..., "jaccard": ...}`` over the top ``top_k`` genes.
    """
    raise NotImplementedError


def perturbation_discrimination(
    predicted: dict[str, np.ndarray],
    observed: dict[str, np.ndarray],
) -> float:
    """How well a prediction identifies its own perturbation among the others.

    For each target gene, rank all observed effect vectors in the held-out context by distance to
    the predicted one, and take the normalised rank of the correct gene. 0 is perfect, 0.5 is
    chance. A model that predicts a shared stress response scores near chance however well it
    matches the population.

    Args:
        predicted: ``{target_gene: effect_vector}`` for the held-out context.
        observed: ``{target_gene: effect_vector}``, same keys.
    """
    raise NotImplementedError
