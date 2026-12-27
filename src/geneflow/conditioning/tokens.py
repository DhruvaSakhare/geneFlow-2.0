"""Conditioning as a set of tokens, one per information layer.

The alternative — concatenating every layer into one wide vector — makes the question we
actually care about hard to ask. We want to know what each layer *adds*: the STRING
interactome against GO terms against DepMap co-dependency against ESM-C sequence, and the
cell-line context against all of them. If the layers arrive as one flat vector, removing one
changes the input width and every downstream weight along with it, so the ablated model is not
the same model with less information, it is a different model.

Keeping each layer as its own token fixes that. A layer is dropped by masking it out, the
weights are untouched, and the cross-attention in the velocity field tells us how much the
model reached for each layer while it was there.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ConditioningTokens:
    """A batch of conditioning tokens.

    Attributes:
        values: Shape ``(batch, n_layers, token_dim)``. One token per information layer,
            already projected to a common width.
        mask: Shape ``(batch, n_layers)``, True where the token is usable. False means either
            the layer has no annotation for this key (STRING, GO, DepMap and ESM-C each miss a
            different slice of target genes) or the layer was ablated.
        names: Layer name per token column, e.g.
            ``["cell_embedding", "tf_activity", "space", "gnn", "go", "depmap", "esmc"]``.
            One token per layer, so the names are unique.
    """

    values: torch.Tensor
    mask: torch.Tensor
    names: list[str]

    def __post_init__(self) -> None:
        if self.values.ndim != 3:
            raise ValueError(
                f"values must be (batch, n_layers, token_dim), got {tuple(self.values.shape)}"
            )
        if self.mask.shape != self.values.shape[:2]:
            raise ValueError(
                f"mask {tuple(self.mask.shape)} does not match {tuple(self.values.shape[:2])}"
            )
        if len(self.names) != self.values.shape[1]:
            raise ValueError(f"{len(self.names)} names for {self.values.shape[1]} tokens")
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"layer names must be unique, got {self.names}")

    @property
    def n_layers(self) -> int:
        return len(self.names)

    @property
    def token_dim(self) -> int:
        return int(self.values.shape[-1])

    def index(self, name: str) -> int:
        """Column of one layer."""
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(f"unknown layer {name!r}; have {self.names}") from None

    def attention_by_layer(self, weights: torch.Tensor) -> dict[str, torch.Tensor]:
        """Label attention weights by layer.

        A readout, not an attribution: it says where the model looked, not how much the answer
        depended on it. See :mod:`geneflow.evaluation.ablation`.

        Args:
            weights: ``(..., n_layers)`` as returned by the velocity field.

        Returns:
            ``{layer_name: (...,)}``.
        """
        if weights.shape[-1] != self.n_layers:
            raise ValueError(f"expected {self.n_layers} columns, got {weights.shape[-1]}")
        return {name: weights[..., i] for i, name in enumerate(self.names)}

    def expand(self, n_rows: int) -> ConditioningTokens:
        """Broadcast a single row to ``n_rows``, for sampling one perturbation over a population.

        One ``(cell line, target gene)`` pair conditions every cell being transported, so the
        tokens are built once and expanded rather than rebuilt per cell.
        """
        if self.values.shape[0] == n_rows:
            return self
        if self.values.shape[0] != 1:
            raise ValueError(
                f"can only broadcast a single row, got {self.values.shape[0]} rows for {n_rows}"
            )
        return ConditioningTokens(
            values=self.values.expand(n_rows, -1, -1),
            mask=self.mask.expand(n_rows, -1),
            names=list(self.names),
        )

    def drop(self, *names: str) -> ConditioningTokens:
        """Mask out one or more layers, leaving the weights alone.

        This is the ablation: same model, same shapes, less information.
        """
        mask = self.mask.clone()
        for name in names:
            mask[:, self.index(name)] = False
        return ConditioningTokens(values=self.values, mask=mask, names=list(self.names))

    def keep_only(self, *names: str) -> ConditioningTokens:
        """Mask out every layer except the ones named."""
        keep = {self.index(name) for name in names}
        mask = self.mask.clone()
        for i in range(self.n_layers):
            if i not in keep:
                mask[:, i] = False
        return ConditioningTokens(values=self.values, mask=mask, names=list(self.names))

    def to(self, device: torch.device | str) -> ConditioningTokens:
        return ConditioningTokens(
            values=self.values.to(device),
            mask=self.mask.to(device),
            names=list(self.names),
        )
