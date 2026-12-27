"""Cross-attention over the conditioning layers.

The cell state is one query; the information layers are the keys and values. Each block of the
velocity field asks the layers what it needs at that depth, which is both more expressive than a
single fixed projection and directly readable: the attention weights say how much the model
leaned on STRING versus GO versus DepMap versus ESM-C versus the cell-line context, per cell and
per integration step.
"""

from __future__ import annotations

import torch
from torch import nn

from geneflow.conditioning.tokens import ConditioningTokens


class LayerTokenizer(nn.Module):
    """Projects each information layer's raw block to a common token width.

    Every layer gets its own projection — their widths differ by an order of magnitude (a 960-d
    ESM-C embedding against a 64-d DepMap block) and a shared projection would force them onto
    the same scale. A learned per-layer embedding is added so that attention can tell the layers
    apart once they are all the same width.

    Args:
        layer_dims: ``{layer_name: input_width}``, in the order the tokens should appear.
        token_dim: Common width after projection.
        dropout: Dropout applied to each token, which also acts as a mild layer dropout.
    """

    def __init__(
        self,
        layer_dims: dict[str, int],
        token_dim: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not layer_dims:
            raise ValueError("layer_dims must name at least one conditioning layer")
        self.names = list(layer_dims)
        self.token_dim = token_dim
        self.proj = nn.ModuleDict(
            {
                name: nn.Sequential(nn.Linear(dim, token_dim), nn.LayerNorm(token_dim))
                for name, dim in layer_dims.items()
            }
        )
        self.layer_embedding = nn.Parameter(torch.zeros(len(layer_dims), token_dim))
        nn.init.normal_(self.layer_embedding, std=0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        blocks: dict[str, torch.Tensor],
        coverage: dict[str, torch.Tensor] | None = None,
    ) -> ConditioningTokens:
        """Build tokens from the per-layer blocks.

        Args:
            blocks: ``{layer_name: (batch, input_width)}``. Every configured layer must appear;
                a layer with no annotation for a row should still appear, zero-filled, with
                ``coverage`` saying so.
            coverage: ``{layer_name: (batch,)}`` boolean, True where the layer has a real entry.
                Missing entries default to fully covered.

        Returns:
            Tokens of shape ``(batch, n_layers, token_dim)`` with the coverage mask.
        """
        missing = set(self.names) - set(blocks)
        if missing:
            raise KeyError(f"missing conditioning blocks: {sorted(missing)}")

        tokens, masks = [], []
        for i, name in enumerate(self.names):
            block = blocks[name]
            token = self.proj[name](block) + self.layer_embedding[i]
            tokens.append(self.dropout(token))
            if coverage is not None and name in coverage:
                masks.append(coverage[name].bool())
            else:
                masks.append(torch.ones(block.shape[0], dtype=torch.bool, device=block.device))

        return ConditioningTokens(
            values=torch.stack(tokens, dim=1),
            mask=torch.stack(masks, dim=1),
            names=list(self.names),
        )


class CrossAttentionBlock(nn.Module):
    """One residual block: cross-attend to the conditioning layers, then a feed-forward.

    Pre-norm throughout, and both residual branches are zero-initialised so an untrained field
    predicts no motion rather than noise.

    Args:
        width: Width of the cell-state stream.
        token_dim: Width of the conditioning tokens.
        n_heads: Attention heads.
        dropout: Dropout in attention and the feed-forward.
        ff_mult: Hidden multiplier of the feed-forward.
    """

    def __init__(
        self,
        width: int,
        token_dim: int,
        n_heads: int = 8,
        dropout: float = 0.0,
        ff_mult: int = 4,
    ) -> None:
        super().__init__()
        if width % n_heads != 0:
            raise ValueError(f"width {width} must be divisible by n_heads {n_heads}")
        self.norm_q = nn.LayerNorm(width)
        self.norm_kv = nn.LayerNorm(token_dim)
        self.kv_proj = nn.Linear(token_dim, width)
        self.attn = nn.MultiheadAttention(
            embed_dim=width, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.attn_out = nn.Linear(width, width)
        nn.init.zeros_(self.attn_out.weight)
        nn.init.zeros_(self.attn_out.bias)

        self.norm_ff = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, width * ff_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * ff_mult, width),
        )
        nn.init.zeros_(self.ff[-1].weight)
        nn.init.zeros_(self.ff[-1].bias)

    def forward(
        self,
        h: torch.Tensor,
        tokens: ConditioningTokens,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            h: Cell state, shape ``(batch, width)``.
            tokens: Conditioning tokens.
            need_weights: Also return the per-layer attention weights.

        Returns:
            ``(h, weights)`` where ``weights`` is ``(batch, n_layers)`` or None.
        """
        kv = self.kv_proj(self.norm_kv(tokens.values))
        query = self.norm_q(h).unsqueeze(1)

        # A row whose every layer is masked would make softmax undefined; let such a row attend
        # to everything and rely on the zero-filled blocks instead of producing NaNs.
        key_padding_mask = ~tokens.mask
        all_masked = key_padding_mask.all(dim=1, keepdim=True)
        key_padding_mask = key_padding_mask & ~all_masked

        attended, weights = self.attn(
            query,
            kv,
            kv,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        # Rows with nothing to attend to get no conditioning signal at all.
        attended = attended.squeeze(1) * (~all_masked).to(attended.dtype)
        h = h + self.attn_out(attended)
        h = h + self.ff(self.norm_ff(h))
        return h, (weights.squeeze(1) if weights is not None else None)
