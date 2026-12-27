"""Integrating the learned velocity field.

Prediction means pushing a context's control cells along the field from ``t = 0`` to ``t = 1``.
The field is trained on straight paths, so a fixed-step Euler or midpoint scheme is enough and
far cheaper than an adaptive solver over tens of thousands of cells.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from geneflow.conditioning.tokens import ConditioningTokens
from geneflow.models.velocity_field import CrossAttentionVelocityField, VelocityField


def integrate(
    velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    z_0: torch.Tensor,
    n_steps: int = 50,
    method: str = "midpoint",
    return_trajectory: bool = False,
) -> torch.Tensor:
    """Integrate ``dz/dt = velocity_fn(z, t)`` from ``t = 0`` to ``t = 1``.

    Args:
        velocity_fn: Takes ``(z, t)`` with ``t`` of shape ``(batch,)`` and returns a velocity of
            the same shape as ``z``.
        z_0: Starting points, shape ``(batch, latent_dim)``.
        n_steps: Number of fixed steps.
        method: ``"euler"`` or ``"midpoint"``.
        return_trajectory: Return every intermediate state instead of only the endpoint.

    Returns:
        ``(batch, latent_dim)``, or ``(n_steps + 1, batch, latent_dim)`` with a trajectory.
    """
    if method not in {"euler", "midpoint"}:
        raise ValueError(f"unknown method {method!r}")
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")

    dt = 1.0 / n_steps
    z = z_0
    trajectory = [z_0] if return_trajectory else []
    for step in range(n_steps):
        t = torch.full((z.shape[0],), step * dt, device=z.device, dtype=z.dtype)
        if method == "euler":
            z = z + dt * velocity_fn(z, t)
        else:
            k1 = velocity_fn(z, t)
            z_mid = z + 0.5 * dt * k1
            z = z + dt * velocity_fn(z_mid, t + 0.5 * dt)
        if return_trajectory:
            trajectory.append(z)
    return torch.stack(trajectory) if return_trajectory else z


class FlowSampler:
    """Predicts a perturbed population from a control population.

    Works with either velocity field: the cross-attention model, which conditions on
    :class:`~geneflow.conditioning.tokens.ConditioningTokens`, and the FiLM baseline, which
    takes a flat vector.

    Args:
        field: The trained velocity field.
        n_steps: Integration steps.
        method: Integration scheme.
    """

    def __init__(
        self,
        field: VelocityField | CrossAttentionVelocityField,
        n_steps: int = 50,
        method: str = "midpoint",
    ) -> None:
        self.field = field
        self.n_steps = n_steps
        self.method = method

    @torch.no_grad()
    def sample(
        self,
        z_control: torch.Tensor,
        cond: torch.Tensor | ConditioningTokens,
        return_trajectory: bool = False,
    ) -> torch.Tensor:
        """Transport control latents to predicted perturbed latents.

        Args:
            z_control: Control cells, shape ``(n_cells, latent_dim)``.
            cond: Conditioning tokens for the cross-attention field, or a
                ``(n_cells, cond_dim)`` tensor for the FiLM one. A single row is broadcast over
                the population, since one ``(cell line, target gene)`` pair conditions every
                cell being transported.
            return_trajectory: Keep the intermediate states.
        """
        self.field.eval()
        n_cells = z_control.shape[0]
        if isinstance(cond, ConditioningTokens):
            cond = cond.expand(n_cells)
        else:
            if cond.shape[0] == 1 and n_cells != 1:
                cond = cond.expand(n_cells, -1)
            if cond.shape[0] != n_cells:
                raise ValueError(
                    "cond must have one row per cell, or exactly one row to broadcast"
                )

        def velocity_fn(z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return self.field(z, t, cond, z_source=z_control)

        return integrate(
            velocity_fn,
            z_control,
            n_steps=self.n_steps,
            method=self.method,
            return_trajectory=return_trajectory,
        )
