import pytest
import torch

from geneflow.models.velocity_field import VelocityField, timestep_embedding
from tests.conftest import BATCH, COND_DIM, LATENT_DIM


def test_timestep_embedding_shape_and_range():
    t = torch.rand(BATCH)
    emb = timestep_embedding(t, 64)
    assert emb.shape == (BATCH, 64)
    assert emb.abs().max() <= 1.0


def test_timestep_embedding_rejects_odd_dim():
    with pytest.raises(ValueError):
        timestep_embedding(torch.rand(4), 63)


def test_forward_shape(latents, cond):
    z_0, _ = latents
    field = VelocityField(LATENT_DIM, COND_DIM, width=32, depth=2, time_dim=16)
    v = field(z_0, torch.rand(BATCH), cond, z_source=z_0)
    assert v.shape == (BATCH, LATENT_DIM)


def test_untrained_field_predicts_zero_velocity(latents, cond):
    """Output and residual projections are zero-initialised, so an untrained field is the identity
    map under integration rather than a source of noise."""
    z_0, _ = latents
    field = VelocityField(LATENT_DIM, COND_DIM, width=32, depth=2, time_dim=16)
    v = field(z_0, torch.rand(BATCH), cond, z_source=z_0)
    assert torch.allclose(v, torch.zeros_like(v))


def test_source_conditioning_is_required_when_enabled(latents, cond):
    z_0, _ = latents
    field = VelocityField(LATENT_DIM, COND_DIM, width=32, depth=2, time_dim=16)
    with pytest.raises(ValueError):
        field(z_0, torch.rand(BATCH), cond)
