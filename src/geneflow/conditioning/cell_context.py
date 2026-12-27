"""Cell-line context.

Everything here is computed from a line's *control* cells alone, so it is obtainable for a context
the model has never been trained on — which is the whole point of the challenge.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from geneflow.conditioning.base import ConditioningSource


class CellEmbeddingContext(ConditioningSource):
    """The line's position in the foundation model's latent space.

    Summarised as the mean (and optionally the standard deviation) of its control-cell latents.

    Args:
        latents: Control-cell latents per line, ``{cell_line: (n_cells, latent_dim)}``.
        include_dispersion: Concatenate the per-dimension standard deviation as well as the mean,
            doubling :attr:`dim`. Population spread differs markedly between lines and the flow's
            target is a population, not a point.
    """

    key_kind = "cell_line"
    name = "cell_embedding"

    def __init__(
        self,
        latents: dict[str, np.ndarray] | None = None,
        include_dispersion: bool = True,
    ) -> None:
        self.include_dispersion = include_dispersion
        self._summary: dict[str, np.ndarray] = {}
        self.dim = 0
        if latents:
            self.fit(latents)

    def fit(self, latents: dict[str, np.ndarray]) -> CellEmbeddingContext:
        """Summarise each line's control latents."""
        for line, matrix in latents.items():
            matrix = np.asarray(matrix, dtype=np.float32)
            parts = [matrix.mean(axis=0)]
            if self.include_dispersion:
                parts.append(matrix.std(axis=0))
            self._summary[line] = np.concatenate(parts).astype(np.float32)
        self.dim = int(next(iter(self._summary.values())).shape[0]) if self._summary else 0
        return self

    def state_dict(self) -> dict[str, object]:
        """The fitted per-line summaries, for a checkpoint to carry.

        This is the only conditioning state that is learned from data rather than read from a
        frozen asset, so it is the only part a checkpoint cannot otherwise reconstruct. Without
        it, evaluating a saved model means refitting these summaries from the training contexts —
        rereading them off disk, and silently producing different conditioning if that data has
        moved.
        """
        return {
            "include_dispersion": self.include_dispersion,
            "dim": self.dim,
            "summary": {line: vector.tolist() for line, vector in self._summary.items()},
        }

    def load_state_dict(self, state: Mapping[str, object]) -> CellEmbeddingContext:
        """Restore :meth:`state_dict`."""
        self.include_dispersion = bool(state["include_dispersion"])
        self._summary = {
            str(line): np.asarray(vector, dtype=np.float32)
            for line, vector in dict(state["summary"]).items()  # type: ignore[arg-type]
        }
        self.dim = int(state["dim"])
        return self

    def embed(self, keys: list[str]) -> np.ndarray:
        out = np.zeros((len(keys), self.dim), dtype=np.float32)
        for row, key in enumerate(keys):
            if key in self._summary:
                out[row] = self._summary[key]
        return out

    def covers(self, keys: list[str]) -> np.ndarray:
        return np.array([key in self._summary for key in keys], dtype=bool)


class TFActivityContext(ConditioningSource):
    """Transcription-factor activity per cell line.

    Inferred with decoupleR over the CollecTRI network from the line's control cells. TF activity
    is a compact, mechanistic description of a context: two lines with very different expression
    may still share a regulatory state, which raw embeddings alone obscure.

    Args:
        activities: Precomputed ``{cell_line: (n_tfs,)}`` activity scores.
        tf_names: Names of the TFs, in column order.
        method: decoupleR method used to compute activities
            (``"ulm"``, ``"mlm"`` or ``"wsum"``).
    """

    key_kind = "cell_line"
    name = "tf_activity"

    def __init__(
        self,
        activities: dict[str, np.ndarray] | None = None,
        tf_names: list[str] | None = None,
        method: str = "ulm",
    ) -> None:
        self.method = method
        self.tf_names = tf_names or []
        self._activities = dict(activities or {})
        self.dim = len(self.tf_names)

    @classmethod
    def from_controls(
        cls,
        controls: dict[str, np.ndarray],
        gene_names: list[str],
        network: object | None = None,
        method: str = "ulm",
    ) -> TFActivityContext:
        """Run decoupleR over CollecTRI on each line's pseudobulked control profile.

        Args:
            controls: ``{cell_line: (n_cells, n_genes)}`` normalised control expression.
            gene_names: Gene symbols matching the columns.
            network: A CollecTRI edge table. If ``None``, it is fetched via ``decoupler``'s
                ``get_collectri``, which needs network access.
            method: decoupleR method.
        """
        raise NotImplementedError(
            "TFActivityContext.from_controls: pseudobulk per line, then run decoupler over "
            "CollecTRI and store the per-TF scores."
        )

    @classmethod
    def load(cls, path: str | Path) -> TFActivityContext:
        """Load precomputed activities from a cached table."""
        raise NotImplementedError

    def embed(self, keys: list[str]) -> np.ndarray:
        out = np.zeros((len(keys), self.dim), dtype=np.float32)
        for row, key in enumerate(keys):
            if key in self._activities:
                out[row] = self._activities[key]
        return out

    def covers(self, keys: list[str]) -> np.ndarray:
        return np.array([key in self._activities for key in keys], dtype=bool)
