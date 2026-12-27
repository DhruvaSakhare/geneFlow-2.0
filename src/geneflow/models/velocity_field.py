"""The velocity field ``v_theta(z, t, c)``.

Two variants, both residual stacks over the latent cell with time embedded sinusoidally:

- :class:`VelocityField` injects a single flat conditioning vector by FiLM at every block. It is
  the cheap baseline, and the control for the attention variant.
- :class:`CrossAttentionVelocityField` keeps each information layer as its own token and lets
  every block attend over them. This is the main model: it makes layer ablation a masking
  operation rather than an architecture change, and its attention weights report how much each
  layer was used.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from geneflow.conditioning.tokens import ConditioningTokens
from geneflow.models.cross_attention import CrossAttentionBlock, LayerTokenizer


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10_000.0) -> torch.Tensor:
    """Sinusoidal embedding of a continuous time in ``[0, 1]``.

    Args:
        t: Times, shape ``(batch,)`` or ``(batch, 1)``.
        dim: Width of the embedding; must be even.
        max_period: Longest sinusoid period.

    Returns:
        Shape ``(batch, dim)``.
    """
    if dim % 2 != 0:
        raise ValueError(f"timestep embedding dim must be even, got {dim}")
    t = t.reshape(-1).float()
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    angles = t[:, None] * freqs[None, :]
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


class FiLMBlock(nn.Module):
    """A residual block whose scale and shift come from the conditioning vector."""

    def __init__(self, width: int, cond_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.film = nn.Linear(cond_dim, 2 * width)
        self.net = nn.Sequential(
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )
        # Start as the identity, so an untrained field predicts no motion rather than noise.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(cond).chunk(2, dim=-1)
        return h + self.net(self.norm(h) * (1 + scale) + shift)


class VelocityField(nn.Module):
    """Predicts the velocity of a latent cell at time ``t`` under conditioning ``c``.

    Args:
        latent_dim: Dimensionality of the latent cell space.
        cond_dim: Width of the assembled conditioning vector.
        width: Hidden width.
        depth: Number of residual blocks.
        time_dim: Width of the sinusoidal time embedding.
        dropout: Dropout inside each block.
        condition_on_source: Also feed the cell's own starting latent ``z_0``. The transport is
            population-to-population, but which control cell you started from is informative, and
            it costs one extra input block.
    """

    def __init__(
        self,
        latent_dim: int,
        cond_dim: int,
        width: int = 1024,
        depth: int = 6,
        time_dim: int = 128,
        dropout: float = 0.0,
        condition_on_source: bool = True,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.cond_dim = cond_dim
        self.time_dim = time_dim
        self.condition_on_source = condition_on_source

        in_dim = latent_dim * (2 if condition_on_source else 1)
        self.input_proj = nn.Linear(in_dim, width)
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim + time_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList(
            [FiLMBlock(width, width, dropout=dropout) for _ in range(depth)]
        )
        self.out_norm = nn.LayerNorm(width)
        self.output_proj = nn.Linear(width, latent_dim)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        z_source: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the velocity.

        Args:
            z: Latent cells at time ``t``, shape ``(batch, latent_dim)``.
            t: Times in ``[0, 1]``, shape ``(batch,)`` or ``(batch, 1)``.
            cond: Conditioning vectors, shape ``(batch, cond_dim)``.
            z_source: Starting latents, shape ``(batch, latent_dim)``. Required when
                ``condition_on_source`` is set.

        Returns:
            Velocities, shape ``(batch, latent_dim)``.
        """
        if self.condition_on_source:
            if z_source is None:
                raise ValueError("z_source is required when condition_on_source=True")
            h = self.input_proj(torch.cat([z, z_source], dim=-1))
        else:
            h = self.input_proj(z)

        c = self.cond_proj(torch.cat([cond, timestep_embedding(t, self.time_dim)], dim=-1))
        for block in self.blocks:
            h = block(h, c)
        return self.output_proj(self.out_norm(h))


class CrossAttentionVelocityField(nn.Module):
    """Velocity field that cross-attends to the conditioning layers instead of flattening them.

    Same stream as :class:`VelocityField` — latent cell in, velocity out, zero-initialised so an
    untrained field predicts no motion — but each block queries the information layers rather
    than reading one fixed projection of their concatenation. Two reasons that matters here:

    1. Ablation is honest. Dropping STRING means masking one token; the weights and shapes are
       untouched, so the ablated model really is the same model with less information.
    2. The attention weights are a readout. ``forward(..., need_weights=True)`` returns how much
       each layer was attended to, per cell and per time step, which is a direct answer to what
       each layer contributes and where in the trajectory it matters.

    Args:
        latent_dim: Dimensionality of the latent cell space.
        layer_dims: ``{layer_name: raw_width}`` for the conditioning layers.
        token_dim: Common token width after per-layer projection.
        width: Hidden width of the cell-state stream.
        depth: Number of cross-attention blocks.
        n_heads: Attention heads per block.
        time_dim: Width of the sinusoidal time embedding.
        dropout: Dropout in the blocks and the tokenizer.
        condition_on_source: Also feed the cell's own starting latent ``z_0``.
    """

    def __init__(
        self,
        latent_dim: int,
        layer_dims: dict[str, int],
        token_dim: int = 256,
        width: int = 1024,
        depth: int = 6,
        n_heads: int = 8,
        time_dim: int = 128,
        dropout: float = 0.0,
        condition_on_source: bool = True,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.time_dim = time_dim
        self.condition_on_source = condition_on_source
        self.layer_names = list(layer_dims)

        self.tokenizer = LayerTokenizer(layer_dims, token_dim=token_dim, dropout=dropout)

        in_dim = latent_dim * (2 if condition_on_source else 1)
        self.input_proj = nn.Linear(in_dim, width)
        self.time_proj = nn.Sequential(
            nn.Linear(time_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList(
            [
                CrossAttentionBlock(width, token_dim, n_heads=n_heads, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.out_norm = nn.LayerNorm(width)
        self.output_proj = nn.Linear(width, latent_dim)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        cond: ConditioningTokens,
        z_source: torch.Tensor | None = None,
        need_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute the velocity.

        Args:
            z: Latent cells at time ``t``, shape ``(batch, latent_dim)``.
            t: Times in ``[0, 1]``, shape ``(batch,)`` or ``(batch, 1)``.
            cond: Conditioning tokens, or the raw per-layer blocks to tokenize.
            z_source: Starting latents; required when ``condition_on_source`` is set.
            need_weights: Also return attention weights, shape ``(batch, depth, n_layers)``.

        Returns:
            Velocities ``(batch, latent_dim)``, and the weights if asked for.
        """
        if self.condition_on_source:
            if z_source is None:
                raise ValueError("z_source is required when condition_on_source=True")
            h = self.input_proj(torch.cat([z, z_source], dim=-1))
        else:
            h = self.input_proj(z)

        h = h + self.time_proj(timestep_embedding(t, self.time_dim))

        weights: list[torch.Tensor] = []
        for block in self.blocks:
            h, w = block(h, cond, need_weights=need_weights)
            if need_weights and w is not None:
                weights.append(w)

        velocity = self.output_proj(self.out_norm(h))
        if need_weights:
            return velocity, torch.stack(weights, dim=1)
        return velocity

    def tokenize(
        self,
        blocks: dict[str, torch.Tensor],
        coverage: dict[str, torch.Tensor] | None = None,
    ) -> ConditioningTokens:
        """Convenience wrapper over the tokenizer."""
        return self.tokenizer(blocks, coverage)
