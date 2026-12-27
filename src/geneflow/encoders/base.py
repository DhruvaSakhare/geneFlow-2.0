"""The encoder interface — the latent space the flow lives in.

An encoder maps cells into a latent space that does not depend on which genes a given dataset
measured. That property is what lets seven differently-assayed cell lines train one flow.

Three kinds of latent space are supported, and which one is used is a config choice, not a code
change, because comparing them is part of the experiment:

- **PCA** (:class:`~geneflow.encoders.pca.PCAEncoder`) — fit on the training expression. Linear,
  invertible, cheap, and the honest baseline: if flow matching in PCA space does as well as flow
  matching in a foundation-model space, the foundation model is not earning its keep.
- **A foundation cell embedding** (:class:`~geneflow.encoders.uce.UCEEncoder`,
  :class:`~geneflow.encoders.state_embedding.StateEmbeddingEncoder`) — frozen, pretrained on
  atlases far larger than ours, and gene-panel independent by construction. Not invertible, so
  it needs the learned :class:`~geneflow.encoders.decoder.ExpressionDecoder`.
- **Our own VAE** (:class:`~geneflow.encoders.vae.VAEEncoder`) — trained on our seven lines, so
  the latent space is shaped by the data the flow actually has to transport, and the decoder
  comes with it. More capacity to overfit seven contexts than PCA, less prior knowledge than a
  foundation model.

Encoders are frozen feature extractors during flow training: cells are encoded once and cached
(``geneflow encode``), whichever kind is in use. The VAE is trained first, in its own pass.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class CellEncoder(ABC):
    """Maps an expression matrix to latent cell embeddings."""

    #: Dimensionality of the latent space the encoder produces.
    latent_dim: int
    #: Whether :meth:`decode` is available, i.e. the encoder carries its own inverse. PCA and
    #: the VAE do; a frozen foundation model does not, and needs a separately trained decoder.
    invertible: bool = False
    #: Whether the encoder has to be fitted on our data before use.
    requires_fit: bool = False

    @abstractmethod
    def encode(
        self,
        counts: np.ndarray,
        gene_names: list[str],
        batch_size: int = 64,
    ) -> np.ndarray:
        """Encode cells.

        Args:
            counts: Expression matrix, shape ``(n_cells, n_genes)``.
            gene_names: Gene symbols matching the columns of ``counts``.
            batch_size: Cells per forward pass.

        Returns:
            Latents of shape ``(n_cells, latent_dim)``, dtype float32.
        """

    def decode(self, latents: np.ndarray) -> np.ndarray:
        """Map latents back to expression, for encoders that can.

        Args:
            latents: Shape ``(n_cells, latent_dim)``.

        Returns:
            Expression of shape ``(n_cells, n_genes)``.

        Raises:
            NotImplementedError: If :attr:`invertible` is False — use a trained
                :class:`~geneflow.encoders.decoder.ExpressionDecoder` instead.
        """
        raise NotImplementedError(
            f"{type(self).__name__} is not invertible; decode with a trained ExpressionDecoder"
        )

    def fit(self, counts: np.ndarray, gene_names: list[str]) -> CellEncoder:
        """Fit the encoder on training expression, for encoders that need it.

        Pretrained encoders ignore this and return themselves.
        """
        return self

    @abstractmethod
    def load_weights(self, path: str | Path) -> None:
        """Load pretrained or previously fitted weights from ``path``."""

    def save_weights(self, path: str | Path) -> None:
        """Persist a fitted encoder. Only meaningful for encoders we fit ourselves."""
        raise NotImplementedError(f"{type(self).__name__} has nothing of its own to save")

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"{type(self).__name__}(latent_dim={getattr(self, 'latent_dim', '?')})"
