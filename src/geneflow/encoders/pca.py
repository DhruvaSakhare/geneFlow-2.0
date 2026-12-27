"""PCA latent space — the baseline the other two have to beat.

Linear, invertible in closed form, fitted in minutes on a laptop, and with no pretraining it
cannot have seen anything our seven lines did not. If conditional flow matching in PCA space
matches flow matching in a foundation-model space, then the foundation model is not contributing
and we should say so.

Fitted on log1p-normalised expression over the highly variable panel, i.e. the same matrix the
decoder reconstructs, so reconstruction error is comparable across the three latent spaces.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from geneflow.encoders.base import CellEncoder


class PCAEncoder(CellEncoder):
    """Truncated PCA over the gene panel.

    Args:
        latent_dim: Number of components.
        whiten: Scale components to unit variance. Worth having on: the flow's loss is isotropic
            in latent space, so without whitening the first component dominates the transport.
        random_state: Seed for the randomised SVD solver.
    """

    invertible = True
    requires_fit = True

    def __init__(self, latent_dim: int = 128, whiten: bool = True, random_state: int = 0) -> None:
        self.latent_dim = latent_dim
        self.whiten = whiten
        self.random_state = random_state
        self._pca: PCA | None = None
        self._gene_names: list[str] | None = None

    @property
    def fitted(self) -> bool:
        return self._pca is not None

    @property
    def gene_names(self) -> list[str] | None:
        """The panel this basis was fitted over, or ``None`` before a fit.

        Public because the caller has to be able to check it: loading a cached basis fitted over
        a different gene panel would silently re-interpret the columns, and the components would
        describe a space the current data is not in.
        """
        return list(self._gene_names) if self._gene_names is not None else None

    def fit(self, counts: np.ndarray, gene_names: list[str]) -> PCAEncoder:
        """Fit on ``(n_cells, n_genes)`` log1p expression.

        Fit on training cells only. Fitting on the held-out cell line would leak exactly the
        thing the project claims to predict: an unseen context.
        """
        if counts.shape[1] != len(gene_names):
            raise ValueError(f"{counts.shape[1]} columns but {len(gene_names)} gene names")
        if self.latent_dim > min(counts.shape):
            raise ValueError(
                f"latent_dim {self.latent_dim} exceeds min(n_cells, n_genes) = {min(counts.shape)}"
            )
        self._pca = PCA(
            n_components=self.latent_dim,
            whiten=self.whiten,
            random_state=self.random_state,
            svd_solver="randomized",
        ).fit(np.asarray(counts, dtype=np.float32))
        self._gene_names = list(gene_names)
        return self

    def encode(
        self,
        counts: np.ndarray,
        gene_names: list[str],
        batch_size: int = 64,
    ) -> np.ndarray:
        if self._pca is None:
            raise RuntimeError("PCAEncoder.fit must be called before encode")
        counts = self._align(counts, gene_names)
        out = np.empty((counts.shape[0], self.latent_dim), dtype=np.float32)
        for start in range(0, counts.shape[0], max(batch_size, 1)):
            chunk = counts[start : start + batch_size]
            out[start : start + chunk.shape[0]] = self._pca.transform(chunk)
        return out

    def decode(self, latents: np.ndarray) -> np.ndarray:
        if self._pca is None:
            raise RuntimeError("PCAEncoder.fit must be called before decode")
        return self._pca.inverse_transform(np.asarray(latents, dtype=np.float32)).astype(np.float32)

    def explained_variance_ratio(self) -> np.ndarray:
        """Per-component share of variance — how much the panel survives the projection."""
        if self._pca is None:
            raise RuntimeError("PCAEncoder.fit must be called first")
        return self._pca.explained_variance_ratio_.astype(np.float32)

    def _align(self, counts: np.ndarray, gene_names: list[str]) -> np.ndarray:
        """Reorder columns to the fitted gene order, raising if genes are missing.

        PCA is panel-bound, unlike a foundation model: a dataset measuring different genes cannot
        simply be pushed through. This is a real limitation of the baseline, not a bug, so it
        fails loudly rather than silently zero-filling.
        """
        counts = np.asarray(counts, dtype=np.float32)
        if self._gene_names is None or list(gene_names) == self._gene_names:
            return counts
        index = {gene: i for i, gene in enumerate(gene_names)}
        missing = [gene for gene in self._gene_names if gene not in index]
        if missing:
            raise KeyError(
                f"{len(missing)} genes the PCA was fitted on are absent "
                f"(first few: {missing[:5]}); refit or restrict to the shared panel"
            )
        return counts[:, [index[gene] for gene in self._gene_names]]

    def save_weights(self, path: str | Path) -> None:
        if self._pca is None:
            raise RuntimeError("nothing to save: PCAEncoder.fit has not been called")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            components=self._pca.components_,
            mean=self._pca.mean_,
            explained_variance=self._pca.explained_variance_,
            meta=np.array(
                json.dumps(
                    {
                        "latent_dim": self.latent_dim,
                        "whiten": self.whiten,
                        "gene_names": self._gene_names,
                    }
                )
            ),
        )

    def load_weights(self, path: str | Path) -> None:
        data = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        self.latent_dim = meta["latent_dim"]
        self.whiten = meta["whiten"]
        self._gene_names = meta["gene_names"]

        pca = PCA(n_components=self.latent_dim, whiten=self.whiten)
        pca.components_ = data["components"]
        pca.mean_ = data["mean"]
        pca.explained_variance_ = data["explained_variance"]
        pca.n_components_ = self.latent_dim
        pca.n_features_in_ = data["components"].shape[1]
        self._pca = pca
