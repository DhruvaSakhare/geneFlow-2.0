"""Target-gene knowledge layers.

Four views of the knocked-down gene, led by the interactome. They differ in coverage and in what
they say, so each is a separate block of ``c`` and each reports its own coverage mask.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from geneflow.conditioning.base import ConditioningSource


class STRINGInteractome(ConditioningSource):
    """Interactome embedding from the STRING functional network.

    A gene is embedded by its neighbourhood in the network, so that knocking down a gene the model
    has never seen still places it near genes whose knockdowns it has seen. This is the leading
    knowledge layer in the poster.

    Args:
        links: Path to a STRING ``protein.links`` file for the organism (human, 9606).
        aliases: Path to the STRING alias file, for mapping symbols to STRING ids.
        min_score: Minimum combined score for an edge to be kept.
        dim: Embedding width.
        method: ``"node2vec"`` or ``"spectral"``.
    """

    key_kind = "target_gene"
    name = "string"

    def __init__(
        self,
        links: str | Path | None = None,
        aliases: str | Path | None = None,
        min_score: int = 700,
        dim: int = 128,
        method: str = "node2vec",
    ) -> None:
        self.links = Path(links) if links else None
        self.aliases = Path(aliases) if aliases else None
        self.min_score = min_score
        self.dim = dim
        self.method = method
        self._embeddings: dict[str, np.ndarray] = {}

    def fit(self) -> STRINGInteractome:
        """Build the graph and embed its nodes."""
        raise NotImplementedError(
            "STRINGInteractome.fit: load links, threshold by combined score, map aliases to gene "
            "symbols, then embed nodes with node2vec or a spectral embedding."
        )

    def embed(self, keys: list[str]) -> np.ndarray:
        out = np.zeros((len(keys), self.dim), dtype=np.float32)
        for row, key in enumerate(keys):
            if key in self._embeddings:
                out[row] = self._embeddings[key]
        return out

    def covers(self, keys: list[str]) -> np.ndarray:
        return np.array([key in self._embeddings for key in keys], dtype=bool)


class GOTerms(ConditioningSource):
    """Gene Ontology annotations as a (reduced) multi-hot vector.

    Args:
        obo: Path to ``go-basic.obo``.
        annotations: Path to the human GAF annotation file.
        namespaces: Which ontologies to use.
        min_genes: Drop terms annotating fewer genes than this, which removes the long tail of
            terms that would otherwise each identify a single gene.
        dim: Width after dimensionality reduction; ``None`` keeps the raw multi-hot vector.
    """

    key_kind = "target_gene"
    name = "go"

    def __init__(
        self,
        obo: str | Path | None = None,
        annotations: str | Path | None = None,
        namespaces: tuple[str, ...] = ("biological_process", "molecular_function"),
        min_genes: int = 10,
        dim: int | None = 64,
    ) -> None:
        self.obo = Path(obo) if obo else None
        self.annotations = Path(annotations) if annotations else None
        self.namespaces = namespaces
        self.min_genes = min_genes
        self.dim = dim or 0
        self._vectors: dict[str, np.ndarray] = {}

    def fit(self) -> GOTerms:
        """Parse the ontology, propagate annotations up the DAG, filter and reduce."""
        raise NotImplementedError

    def embed(self, keys: list[str]) -> np.ndarray:
        raise NotImplementedError

    def covers(self, keys: list[str]) -> np.ndarray:
        return np.array([key in self._vectors for key in keys], dtype=bool)


class DepMapCoDependency(ConditioningSource):
    """Co-dependency profile from DepMap CRISPR screens.

    Two genes whose knockouts affect viability across cell lines in the same pattern tend to act in
    the same process — a signal that is orthogonal to both sequence and the curated interactome,
    and that is itself measured across cellular contexts.

    Args:
        gene_effect: Path to the DepMap ``CRISPRGeneEffect.csv``.
        dim: Width of the reduced co-dependency embedding.
    """

    key_kind = "target_gene"
    name = "depmap"

    def __init__(self, gene_effect: str | Path | None = None, dim: int = 64) -> None:
        self.gene_effect = Path(gene_effect) if gene_effect else None
        self.dim = dim
        self._embeddings: dict[str, np.ndarray] = {}

    def fit(self) -> DepMapCoDependency:
        """Correlate gene-effect profiles across lines and reduce to ``dim`` components."""
        raise NotImplementedError

    def embed(self, keys: list[str]) -> np.ndarray:
        raise NotImplementedError

    def covers(self, keys: list[str]) -> np.ndarray:
        return np.array([key in self._embeddings for key in keys], dtype=bool)


class ESMCSequence(ConditioningSource):
    """ESM-C protein-language embedding of the target gene's product.

    The only layer that needs no curation, so it covers genes the knowledge bases miss.

    Args:
        embeddings: Path to a cached ``{gene: vector}`` store (``.npz`` or ``.pt``).
        dim: Embedding width of the ESM-C variant used.
        pooling: How per-residue embeddings were pooled (``"mean"`` or ``"cls"``).
    """

    key_kind = "target_gene"
    name = "esmc"

    def __init__(
        self,
        embeddings: str | Path | None = None,
        dim: int = 960,
        pooling: str = "mean",
    ) -> None:
        self.path = Path(embeddings) if embeddings else None
        self.dim = dim
        self.pooling = pooling
        self._embeddings: dict[str, np.ndarray] = {}
        if self.path is not None:
            self.load(self.path)

    def load(self, path: str | Path) -> ESMCSequence:
        """Load cached per-gene embeddings."""
        raise NotImplementedError

    def embed(self, keys: list[str]) -> np.ndarray:
        raise NotImplementedError

    def covers(self, keys: list[str]) -> np.ndarray:
        return np.array([key in self._embeddings for key in keys], dtype=bool)
