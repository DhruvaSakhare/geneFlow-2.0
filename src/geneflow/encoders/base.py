"""The encoder interface.

An encoder maps cells into a shared latent space that does not depend on which genes a given
dataset measured. That property is what lets seven differently-assayed cell lines train one flow.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class CellEncoder(ABC):
    """Maps an expression matrix to latent cell embeddings.

    Encoders are treated as frozen feature extractors: they are not fine-tuned by the training
    loop, so cells are encoded once and cached (see ``scripts/encode_cells.py``).
    """

    #: Dimensionality of the latent space the encoder produces.
    latent_dim: int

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

    @abstractmethod
    def load_weights(self, path: str | Path) -> None:
        """Load pretrained weights from ``path``."""

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"{type(self).__name__}(latent_dim={getattr(self, 'latent_dim', '?')})"
