"""Shared fixtures: small synthetic latent populations, no real data needed."""

from __future__ import annotations

import pytest
import torch

LATENT_DIM = 16
COND_DIM = 8
BATCH = 32


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


@pytest.fixture
def latents() -> tuple[torch.Tensor, torch.Tensor]:
    """A control population and a perturbed population, offset by a fixed shift."""
    z_0 = torch.randn(BATCH, LATENT_DIM)
    z_1 = torch.randn(BATCH, LATENT_DIM) + 3.0
    return z_0, z_1


@pytest.fixture
def cond() -> torch.Tensor:
    return torch.randn(BATCH, COND_DIM)
