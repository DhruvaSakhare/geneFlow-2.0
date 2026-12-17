import pytest
import torch

from geneflow.models.sampler import FlowSampler, integrate
from geneflow.models.velocity_field import VelocityField
from tests.conftest import BATCH, COND_DIM, LATENT_DIM


def test_integrate_constant_velocity_moves_exactly_one_unit():
    z_0 = torch.zeros(4, 3)
    ones = torch.ones(4, 3)
    for method in ("euler", "midpoint"):
        z_1 = integrate(lambda z, t: ones, z_0, n_steps=10, method=method)
        assert torch.allclose(z_1, ones, atol=1e-5)


def test_integrate_rejects_bad_arguments():
    with pytest.raises(ValueError):
        integrate(lambda z, t: z, torch.zeros(2, 2), method="rk4")
    with pytest.raises(ValueError):
        integrate(lambda z, t: z, torch.zeros(2, 2), n_steps=0)


def test_trajectory_has_one_state_per_step_plus_the_start():
    traj = integrate(lambda z, t: torch.ones_like(z), torch.zeros(4, 3), n_steps=5,
                     return_trajectory=True)
    assert traj.shape == (6, 4, 3)
    assert torch.allclose(traj[0], torch.zeros(4, 3))


def test_sampler_broadcasts_a_single_conditioning_row(latents):
    z_0, _ = latents
    field = VelocityField(LATENT_DIM, COND_DIM, width=32, depth=2, time_dim=16)
    sampler = FlowSampler(field, n_steps=4)
    out = sampler.sample(z_0, torch.randn(1, COND_DIM))
    assert out.shape == (BATCH, LATENT_DIM)


def test_sampler_rejects_mismatched_conditioning(latents):
    z_0, _ = latents
    field = VelocityField(LATENT_DIM, COND_DIM, width=32, depth=2, time_dim=16)
    sampler = FlowSampler(field, n_steps=4)
    with pytest.raises(ValueError):
        sampler.sample(z_0, torch.randn(BATCH - 1, COND_DIM))
