"""Cross-attention conditioning: tokens, masking, ablation and the velocity field."""

from __future__ import annotations

import pytest
import torch

from geneflow.conditioning.tokens import ConditioningTokens
from geneflow.models.cross_attention import CrossAttentionBlock, LayerTokenizer
from geneflow.models.velocity_field import CrossAttentionVelocityField

LAYER_DIMS = {"cell_embedding": 32, "tf_activity": 16, "space": 24, "esmc": 48}
BATCH = 12
LATENT = 16


@pytest.fixture
def blocks() -> dict[str, torch.Tensor]:
    return {name: torch.randn(BATCH, dim) for name, dim in LAYER_DIMS.items()}


@pytest.fixture
def tokenizer() -> LayerTokenizer:
    return LayerTokenizer(LAYER_DIMS, token_dim=20)


def test_tokenizer_shapes_and_order(tokenizer: LayerTokenizer, blocks) -> None:
    tokens = tokenizer(blocks)
    assert tokens.values.shape == (BATCH, len(LAYER_DIMS), 20)
    assert tokens.names == list(LAYER_DIMS)
    assert tokens.mask.all()


def test_tokenizer_respects_coverage(tokenizer: LayerTokenizer, blocks) -> None:
    coverage = {"space": torch.zeros(BATCH, dtype=torch.bool)}
    tokens = tokenizer(blocks, coverage)
    assert not tokens.mask[:, tokens.index("space")].any()
    assert tokens.mask[:, tokens.index("esmc")].all()


def test_tokenizer_rejects_missing_layer(tokenizer: LayerTokenizer, blocks) -> None:
    blocks.pop("esmc")
    with pytest.raises(KeyError, match="missing conditioning blocks"):
        tokenizer(blocks)


def test_drop_masks_without_changing_values(tokenizer: LayerTokenizer, blocks) -> None:
    tokens = tokenizer(blocks)
    ablated = tokens.drop("space")
    assert torch.equal(ablated.values, tokens.values)  # same model, less information
    assert not ablated.mask[:, tokens.index("space")].any()
    assert ablated.mask[:, tokens.index("esmc")].all()


def test_keep_only(tokenizer: LayerTokenizer, blocks) -> None:
    tokens = tokenizer(blocks).keep_only("esmc")
    assert tokens.mask[:, tokens.index("esmc")].all()
    assert tokens.mask.sum() == BATCH


def test_unknown_layer_raises(tokenizer: LayerTokenizer, blocks) -> None:
    with pytest.raises(KeyError):
        tokenizer(blocks).drop("not_a_layer")


def test_tokens_validate_shapes() -> None:
    with pytest.raises(ValueError):
        ConditioningTokens(
            torch.randn(4, 3, 8), torch.ones(4, 2, dtype=torch.bool), ["a", "b", "c"]
        )
    with pytest.raises(ValueError):
        ConditioningTokens(torch.randn(4, 3, 8), torch.ones(4, 3, dtype=torch.bool), ["a", "b"])


def test_block_is_identity_at_init(tokenizer: LayerTokenizer, blocks) -> None:
    """Both residual branches are zero-initialised, so the block starts as the identity."""
    block = CrossAttentionBlock(width=32, token_dim=20, n_heads=4)
    h = torch.randn(BATCH, 32)
    out, _ = block(h, tokenizer(blocks))
    assert torch.allclose(out, h, atol=1e-6)


def test_fully_masked_row_is_finite(tokenizer: LayerTokenizer, blocks) -> None:
    """A row with every layer masked must not produce NaNs through the softmax."""
    tokens = tokenizer(blocks)
    mask = tokens.mask.clone()
    mask[0] = False
    tokens = ConditioningTokens(tokens.values, mask, tokens.names)
    block = CrossAttentionBlock(width=32, token_dim=20, n_heads=4)
    out, _ = block(torch.randn(BATCH, 32), tokens)
    assert torch.isfinite(out).all()


def _field() -> CrossAttentionVelocityField:
    return CrossAttentionVelocityField(
        latent_dim=LATENT, layer_dims=LAYER_DIMS, token_dim=20, width=32, depth=2, n_heads=4
    )


def test_velocity_field_is_zero_at_init(blocks) -> None:
    field = _field()
    z, z0, t = torch.randn(BATCH, LATENT), torch.randn(BATCH, LATENT), torch.rand(BATCH)
    v = field(z, t, field.tokenize(blocks), z_source=z0)
    assert v.shape == (BATCH, LATENT)
    assert torch.allclose(v, torch.zeros_like(v))


def test_attention_weights_are_a_distribution_over_layers(blocks) -> None:
    field = _field()
    z, z0, t = torch.randn(BATCH, LATENT), torch.randn(BATCH, LATENT), torch.rand(BATCH)
    _, weights = field(z, t, field.tokenize(blocks), z_source=z0, need_weights=True)
    assert weights.shape == (BATCH, 2, len(LAYER_DIMS))  # batch x depth x layers
    assert torch.allclose(weights.sum(-1), torch.ones(BATCH, 2), atol=1e-5)


def test_masked_layer_receives_no_attention(blocks) -> None:
    field = _field()
    tokens = field.tokenize(blocks).drop("esmc")
    z, z0, t = torch.randn(BATCH, LATENT), torch.randn(BATCH, LATENT), torch.rand(BATCH)
    _, weights = field(z, t, tokens, z_source=z0, need_weights=True)
    assert torch.allclose(
        weights[:, :, tokens.index("esmc")], torch.zeros(BATCH, 2), atol=1e-6
    )


def test_ablation_changes_output_once_trained(blocks) -> None:
    """With non-zero output weights, masking a layer must actually change the velocity."""
    field = _field()
    torch.nn.init.normal_(field.output_proj.weight, std=0.1)
    for block in field.blocks:
        torch.nn.init.normal_(block.attn_out.weight, std=0.1)
    z, z0, t = torch.randn(BATCH, LATENT), torch.randn(BATCH, LATENT), torch.rand(BATCH)
    tokens = field.tokenize(blocks)
    full = field(z, t, tokens, z_source=z0)
    ablated = field(z, t, tokens.drop("space"), z_source=z0)
    assert not torch.allclose(full, ablated)


def test_source_conditioning_is_required(blocks) -> None:
    field = _field()
    with pytest.raises(ValueError, match="z_source"):
        field(torch.randn(BATCH, LATENT), torch.rand(BATCH), field.tokenize(blocks))


def test_width_must_divide_heads() -> None:
    with pytest.raises(ValueError, match="divisible"):
        CrossAttentionBlock(width=30, token_dim=20, n_heads=4)


def test_the_cross_attention_model_can_be_sampled_end_to_end(blocks) -> None:
    """The main model must be samplable, not just trainable — one row broadcast over a
    population, since one (cell line, target gene) pair conditions every cell."""
    from geneflow.models.sampler import FlowSampler

    field = _field()
    torch.nn.init.normal_(field.output_proj.weight, std=0.05)
    single = {name: block[:1] for name, block in blocks.items()}
    tokens = field.tokenize(single)

    predicted = FlowSampler(field, n_steps=4).sample(torch.randn(BATCH, LATENT), tokens)
    assert predicted.shape == (BATCH, LATENT)
    assert torch.isfinite(predicted).all()


def test_sampling_an_ablated_model_works_too(blocks) -> None:
    from geneflow.models.sampler import FlowSampler

    field = _field()
    tokens = field.tokenize({name: block[:1] for name, block in blocks.items()}).drop("space")
    assert FlowSampler(field, n_steps=2).sample(torch.randn(5, LATENT), tokens).shape == (5, LATENT)


def test_expand_refuses_an_ambiguous_broadcast(blocks) -> None:
    tokens = LayerTokenizer(LAYER_DIMS, token_dim=20)(blocks)  # BATCH rows
    with pytest.raises(ValueError, match="single row"):
        tokens.expand(BATCH + 1)


def test_expand_is_a_no_op_when_rows_already_match(blocks) -> None:
    tokens = LayerTokenizer(LAYER_DIMS, token_dim=20)(blocks)
    assert tokens.expand(BATCH) is tokens


def test_attention_by_layer_labels_the_weights(blocks) -> None:
    field = _field()
    tokens = field.tokenize(blocks)
    _, weights = field(
        torch.randn(BATCH, LATENT),
        torch.rand(BATCH),
        tokens,
        z_source=torch.randn(BATCH, LATENT),
        need_weights=True,
    )
    by_layer = tokens.attention_by_layer(weights)
    assert set(by_layer) == set(LAYER_DIMS)
    assert by_layer["space"].shape == (BATCH, 2)


def test_duplicate_layer_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        ConditioningTokens(torch.randn(2, 2, 4), torch.ones(2, 2, dtype=torch.bool), ["a", "a"])
