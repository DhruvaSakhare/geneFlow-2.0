"""Losses.

The flow matching regression is the training signal. The population distances are reported
alongside it: a field can have a low regression loss and still transport the population to the
wrong place, and the population is what the model is judged on.
"""

from __future__ import annotations

import torch


def flow_matching_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean squared error between predicted and target velocities.

    Args:
        predicted: Shape ``(batch, latent_dim)``.
        target: Same shape.
        weights: Optional per-sample weights, shape ``(batch,)``. Used to up-weight the
            under-represented cell lines (HepG2 at 255 perturbations against K562 at 2,161).
    """
    per_sample = torch.mean((predicted - target) ** 2, dim=-1)
    if weights is None:
        return per_sample.mean()
    if weights.shape[0] != per_sample.shape[0]:
        raise ValueError("weights must have one entry per sample")
    return (per_sample * weights).sum() / weights.sum()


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
    """Energy distance between two populations; a kernel-free alternative to MMD."""
    raise NotImplementedError
