import pytest
import torch

from geneflow.models.flow_matching import ConditionalFlowMatcher
from geneflow.models.velocity_field import VelocityField
from tests.conftest import BATCH, COND_DIM, LATENT_DIM


@pytest.fixture
def matcher() -> ConditionalFlowMatcher:
    field = VelocityField(LATENT_DIM, COND_DIM, width=32, depth=2, time_dim=16)
    return ConditionalFlowMatcher(field)


def test_interpolate_endpoints(matcher, latents):
    z_0, z_1 = latents
    at_zero, target = matcher.interpolate(z_0, z_1, torch.zeros(BATCH))
    at_one, _ = matcher.interpolate(z_0, z_1, torch.ones(BATCH))
    assert torch.allclose(at_zero, z_0, atol=1e-6)
    assert torch.allclose(at_one, z_1, atol=1e-6)
    assert torch.allclose(target, z_1 - z_0)


def test_sampled_times_are_in_unit_interval(matcher):
    for sampler in ("uniform", "logit_normal"):
        matcher.time_sampler = sampler
        t = matcher.sample_t(1024, "cpu")
        assert t.shape == (1024,)
        assert (t >= 0).all() and (t <= 1).all()


def test_forward_returns_scalar_loss(matcher, latents, cond):
    z_0, z_1 = latents
    out = matcher(z_0, z_1, cond)
    assert out.loss.ndim == 0
    assert out.predicted_velocity.shape == out.target_velocity.shape == (BATCH, LATENT_DIM)


def test_mismatched_populations_are_rejected(matcher, cond):
    with pytest.raises(ValueError):
        matcher(torch.randn(BATCH, LATENT_DIM), torch.randn(BATCH, LATENT_DIM + 1), cond)


def test_unknown_coupling_and_sampler_are_rejected():
    field = VelocityField(LATENT_DIM, COND_DIM, width=8, depth=1, time_dim=16)
    with pytest.raises(ValueError):
        ConditionalFlowMatcher(field, coupling="nope")
    with pytest.raises(ValueError):
        ConditionalFlowMatcher(field, time_sampler="nope")


def test_field_learns_a_constant_shift(cond):
    """The smallest honest end-to-end check: a control population shifted by a constant should be
    learnable, and the loss should fall."""
    torch.manual_seed(0)
    field = VelocityField(LATENT_DIM, COND_DIM, width=64, depth=2, time_dim=16)
    matcher = ConditionalFlowMatcher(field)
    opt = torch.optim.Adam(field.parameters(), lr=1e-2)

    shift = torch.zeros(LATENT_DIM)
    shift[0] = 5.0
    losses = []
    for _ in range(200):
        z_0 = torch.randn(BATCH, LATENT_DIM)
        z_1 = torch.randn(BATCH, LATENT_DIM) + shift
        out = matcher(z_0, z_1, cond)
        opt.zero_grad()
        out.loss.backward()
        opt.step()
        losses.append(out.loss.item())

    assert sum(losses[-20:]) / 20 < sum(losses[:20]) / 20
