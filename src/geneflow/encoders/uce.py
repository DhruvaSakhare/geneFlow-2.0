"""UCE (Universal Cell Embeddings).

A cross-species model that embeds cells through protein-language representations of the genes they
express, which is why it needs no shared gene panel between datasets.

Weights are not distributed here; point ``configs/model/*.yaml`` at a local checkpoint.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from geneflow.encoders.base import CellEncoder


class UCEEncoder(CellEncoder):
    """Frozen UCE encoder.

    Args:
        checkpoint: Path to the UCE checkpoint. If ``None``, ``load_weights`` must be called
            before ``encode``.
        protein_embeddings: Path to the per-gene protein-language embeddings UCE expects.
        latent_dim: Output dimensionality of the checkpoint (1280 for the released model).
        device: Torch device string.
    """

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        protein_embeddings: str | Path | None = None,
        latent_dim: int = 1280,
        device: str = "cuda",
    ) -> None:
        self.latent_dim = latent_dim
        self.device = device
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.protein_embeddings = Path(protein_embeddings) if protein_embeddings else None
        self._model: object | None = None
        if self.checkpoint is not None:
            self.load_weights(self.checkpoint)

    def load_weights(self, path: str | Path) -> None:
        raise NotImplementedError(
            "UCEEncoder.load_weights: wire up the released UCE checkpoint and its protein "
            "embedding table."
        )

    def encode(
        self,
        counts: np.ndarray,
        gene_names: list[str],
        batch_size: int = 64,
    ) -> np.ndarray:
        raise NotImplementedError
