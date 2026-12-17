"""Conditional flow matching between the control and perturbed populations.

The training objective is the independent-coupling (rectified-flow) form: sample a control cell
``z_0``, a perturbed cell ``z_1`` from the same experiment, a time ``t ~ U(0, 1)``, interpolate,
and regress the field onto the straight-line velocity ``z_1 - z_0``.

Optionally the coupling is replaced by a minibatch optimal-transport coupling, which pairs cells
within the batch by cost before interpolating. Straighter paths follow, so fewer integration steps
are needed at sampling time, and the learned map perturbs each control cell into a nearby
perturbed state rather than scrambling the population.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from geneflow.models.velocity_field import VelocityField


@dataclass
class FlowMatchingOutput:
    """What one training step produced.

    Attributes:
        loss: The flow matching loss, a scalar.
        predicted_velocity: Shape ``(batch, latent_dim)``.
        target_velocity: Shape ``(batch, latent_dim)``.
        t: The sampled times, shape ``(batch,)``.
    """

    loss: torch.Tensor
    predicted_velocity: torch.Tensor
    target_velocity: torch.Tensor
    t: torch.Tensor


class ConditionalFlowMatcher(nn.Module):
    """Trains a :class:`VelocityField` to transport controls onto perturbed cells.

    Args:
        field: The velocity field to train.
        sigma: Width of the Gaussian probability path around the interpolant. ``0`` gives the
            deterministic straight path; a small positive value regularises the field off the
            data manifold, which matters here because the held-out context is off it by
            construction.
        coupling: ``"independent"`` or ``"minibatch_ot"``.
        time_sampler: ``"uniform"``, or ``"logit_normal"`` to spend more capacity near the middle
            of the path where the populations overlap least.
    """

    def __init__(
        self,
        field: VelocityField,
        sigma: float = 0.0,
        coupling: str = "independent",
        time_sampler: str = "uniform",
    ) -> None:
        super().__init__()
        if coupling not in {"independent", "minibatch_ot"}:
            raise ValueError(f"unknown coupling {coupling!r}")
        if time_sampler not in {"uniform", "logit_normal"}:
            raise ValueError(f"unknown time sampler {time_sampler!r}")
        self.field = field
        self.sigma = float(sigma)
        self.coupling = coupling
        self.time_sampler = time_sampler

    def sample_t(self, batch: int, device: torch.device | str) -> torch.Tensor:
        """Sample times in ``[0, 1]``, shape ``(batch,)``."""
        if self.time_sampler == "uniform":
            return torch.rand(batch, device=device)
        return torch.sigmoid(torch.randn(batch, device=device))

    def couple(
        self, z_0: torch.Tensor, z_1: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pair control and perturbed cells within the batch.

        The independent coupling returns them untouched. ``minibatch_ot`` solves the entropic or
        exact assignment on the squared-distance cost and reorders ``z_1`` to match.
        """
        if self.coupling == "independent":
            return z_0, z_1
        raise NotImplementedError(
            "minibatch OT coupling: solve the assignment on torch.cdist(z_0, z_1) ** 2 and "
            "reorder z_1."
        )

    def interpolate(
        self, z_0: torch.Tensor, z_1: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Point on the path at time ``t`` and the velocity to regress onto.

        Returns:
            ``(z_t, target_velocity)``, both shape ``(batch, latent_dim)``.
        """
        t_col = t.reshape(-1, 1)
        z_t = (1.0 - t_col) * z_0 + t_col * z_1
        if self.sigma > 0:
            z_t = z_t + self.sigma * torch.randn_like(z_t)
        return z_t, z_1 - z_0

    def forward(
        self,
        z_0: torch.Tensor,
        z_1: torch.Tensor,
        cond: torch.Tensor,
    ) -> FlowMatchingOutput:
        """One training step's loss.

        Args:
            z_0: Control cells, shape ``(batch, latent_dim)``.
            z_1: Perturbed cells, shape ``(batch, latent_dim)``. Not paired with ``z_0``.
            cond: Conditioning vectors, shape ``(batch, cond_dim)``.
        """
        if z_0.shape != z_1.shape:
            raise ValueError(f"z_0 {tuple(z_0.shape)} and z_1 {tuple(z_1.shape)} must match")
        z_0, z_1 = self.couple(z_0, z_1)
        t = self.sample_t(z_0.shape[0], z_0.device)
        z_t, target = self.interpolate(z_0, z_1, t)
        predicted = self.field(z_t, t, cond, z_source=z_0)
        loss = torch.mean((predicted - target) ** 2)
        return FlowMatchingOutput(
            loss=loss, predicted_velocity=predicted, target_velocity=target, t=t
        )
