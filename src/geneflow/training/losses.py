"""Losses.

The flow matching regression is the training signal. The population distances are reported
alongside it: a field can have a low regression loss and still transport the population to the
wrong place, and the population is what the model is judged on.
"""

from __future__ import annotations

import torch

# Defined with the objective it belongs to; re-exported here so the losses live in one place.
# The import points that way round because a model must not depend on the training package.
from geneflow.models.flow_matching import flow_matching_loss

__all__ = ["flow_matching_loss", "gaussian_mmd", "population_mmd", "energy_distance"]


def gaussian_mmd(x: torch.Tensor, y: torch.Tensor, sigmas: tuple[float, ...]) -> torch.Tensor:
    """Squared maximum mean discrepancy with a sum of RBF kernels."""
    def kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d2 = torch.cdist(a, b) ** 2
        return sum(torch.exp(-d2 / (2 * s**2)) for s in sigmas) / len(sigmas)

    return kernel(x, x).mean() + kernel(y, y).mean() - 2 * kernel(x, y).mean()


def population_mmd(
    predicted: torch.Tensor,
    observed: torch.Tensor,
    sigmas: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0),
) -> torch.Tensor:
    """MMD between a predicted and an observed cell population.

    Args:
        predicted: Shape ``(n_pred, dim)``.
        observed: Shape ``(n_obs, dim)``; need not match ``n_pred``.
        sigmas: RBF bandwidths.
    """
    return gaussian_mmd(predicted, observed, sigmas)


def energy_distance(predicted: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """Energy distance between two populations; a kernel-free alternative to MMD.

    ``E = 2 E|X - Y| - E|X - X'| - E|Y - Y'|`` over Euclidean distances. It is zero exactly when
    the two distributions coincide and positive otherwise, with no bandwidth to choose — which is
    why ``validate`` reports it rather than MMD alone. An RBF MMD with badly scaled sigmas looks
    flat whatever the model does, and the right sigmas differ between the log1p lines and the
    z-scored atlas; the energy distance needs no such per-dataset tuning.

    The within-population terms use the biased V-statistic (the diagonal included). It is a
    constant offset per population rather than a term the model can exploit, and it keeps the
    estimate finite for a population of one.

    Args:
        predicted: Shape ``(n_pred, dim)``.
        observed: Shape ``(n_obs, dim)``; need not match ``n_pred``.

    Returns:
        A non-negative scalar.
    """
    if predicted.ndim != 2 or observed.ndim != 2:
        raise ValueError(
            f"expected two 2-D populations, got {tuple(predicted.shape)} and "
            f"{tuple(observed.shape)}"
        )
    if predicted.shape[1] != observed.shape[1]:
        raise ValueError(
            f"populations disagree on width: {predicted.shape[1]} and {observed.shape[1]}"
        )
    if predicted.shape[0] == 0 or observed.shape[0] == 0:
        raise ValueError("cannot compare an empty population")

    cross = torch.cdist(predicted, observed).mean()
    within_predicted = torch.cdist(predicted, predicted).mean()
    within_observed = torch.cdist(observed, observed).mean()
    # Clamped because the V-statistic can go a hair below zero for identical populations.
    return torch.clamp(2.0 * cross - within_predicted - within_observed, min=0.0)
