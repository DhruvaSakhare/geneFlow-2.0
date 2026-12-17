"""Arc's State Embedding (SE-600M).

Cell embeddings pretrained on large-scale single-cell atlases. Used interchangeably with UCE — the
rest of the model only sees ``(n_cells, latent_dim)`` — so the two can be compared directly under
the same flow and conditioning.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from geneflow.encoders.base import CellEncoder


class StateEmbeddingEncoder(CellEncoder):
    """Frozen SE-600M encoder.

    Args:
        checkpoint: Path to the SE-600M checkpoint.
        latent_dim: Output dimensionality of the checkpoint.
        device: Torch device string.
    """

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        latent_dim: int = 2048,
        device: str = "cuda",
    ) -> None:
        self.latent_dim = latent_dim
        self.device = device
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self._model: object | None = None
        if self.checkpoint is not None:
            self.load_weights(self.checkpoint)

    def load_weights(self, path: str | Path) -> None:
        raise NotImplementedError(
            "StateEmbeddingEncoder.load_weights: wire up the Arc SE-600M checkpoint."
        )

    def encode(
        self,
        counts: np.ndarray,
        gene_names: list[str],
        batch_size: int = 64,
    ) -> np.ndarray:
        raise NotImplementedError
