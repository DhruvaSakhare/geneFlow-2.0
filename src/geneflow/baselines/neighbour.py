"""Nearest-neighbour transfer: borrow the effect of the most similar perturbation.

The question this baseline asks is the one the thesis actually turns on. geneFlow conditions on
several views of the target gene — the STRING interactome frozen and learned, GO, DepMap
co-dependency, ESM-C sequence — on the premise that similar genes have similar knockdown
responses. The crudest possible use of that premise is: find the most similar gene that *was*
measured, and copy its effect. If the full model does not clearly beat that, the conditioning
layers are not being used for more than a lookup, however good the attention maps look.

The similarity source is a config choice, because each one answers a different version of the
question:

* ``"effect"`` — similarity between *observed* effect vectors in the training data. The
  strongest possible neighbour, and the one with the narrowest reach: it can only place a gene
  that was itself measured somewhere in training. Under leave-one-cell-line-out that holds, so
  it reads as "given this gene's response in the donor lines, how far does the nearest other
  perturbation get us". Under the held-out-perturbation protocol it does not hold at all, and the
  model says so rather than inventing a vector.
* ``"features"`` — cosine similarity between knowledge-layer embeddings, so it reaches genes
  never perturbed in training. This is the direct floor for the gene-knowledge conditioning:
  same information, no model.
* ``"graph"`` — adjacency in STRING or CollecTRI, weighted by edge confidence. The floor for the
  GNN layer specifically.

Transfer is additive, as in :mod:`geneflow.baselines.additive`: the neighbours' effects are
averaged and added to the target context's own control cells, so the context contributes its
baseline and the neighbour contributes the response.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from geneflow.conditioning.graph import GeneGraph
from geneflow.models.predictor import (
    PerturbationPredictor,
    PopulationData,
    PredictionRequest,
    pooled_effect,
    resample,
)

SIMILARITY_SOURCES = ("effect", "features", "graph")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity, ``0.0`` when either vector has no length."""
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm == 0.0:
        return 0.0
    return float(np.dot(a, b) / norm)


class GeneSimilarity:
    """How close two target genes are, from vectors or from graph edges.

    Built through one of the classmethods rather than directly, so that the source of the
    similarity is visible at the call site and recorded in the results table.

    Args:
        vectors: ``{gene: vector}``; similarity is cosine.
        edges: ``{gene: {neighbour: weight}}``; similarity is the edge weight, ``0`` for genes
            the graph does not join. Weights are expected in ``(0, 1]``.
        source: Which of :data:`SIMILARITY_SOURCES` this is, for the record.
    """

    def __init__(
        self,
        vectors: Mapping[str, np.ndarray] | None = None,
        edges: Mapping[str, Mapping[str, float]] | None = None,
        source: str = "features",
    ) -> None:
        if (vectors is None) == (edges is None):
            raise ValueError("give exactly one of vectors= or edges=")
        self.vectors = (
            {gene: np.asarray(v, dtype=np.float64).reshape(-1) for gene, v in vectors.items()}
            if vectors is not None
            else None
        )
        self.edges = {gene: dict(n) for gene, n in edges.items()} if edges is not None else None
        self.source = source

    @classmethod
    def from_vectors(
        cls, vectors: Mapping[str, np.ndarray], source: str = "features"
    ) -> GeneSimilarity:
        """Cosine similarity over knowledge-layer embeddings."""
        return cls(vectors=vectors, source=source)

    @classmethod
    def from_effects(cls, data: PopulationData, pool: str = "mean") -> GeneSimilarity:
        """Cosine similarity over observed mean effects in ``data``.

        Call it with the **training** populations only. Built from data that includes the context
        or the perturbations being predicted, it is leakage dressed as a baseline.
        """
        by_gene = data.effects_by_gene()
        return cls(
            vectors={gene: pooled_effect(by_gene, gene, pool) for gene in by_gene},
            source="effect",
        )

    @classmethod
    def from_graph(cls, graph: GeneGraph, min_weight: float = 0.0) -> GeneSimilarity:
        """Edge weights of a :class:`~geneflow.conditioning.graph.GeneGraph` as similarity.

        The graph is symmetrised first: an edge list names an association once, and a neighbour
        that only appears as a source would otherwise be invisible from the other side.
        """
        undirected = graph.to_undirected()
        edges: dict[str, dict[str, float]] = {}
        index = undirected.edge_index.tolist()
        weights = undirected.edge_weight.tolist()
        for source_row, target_row, weight in zip(index[0], index[1], weights, strict=True):
            if weight < min_weight:
                continue
            source_gene = undirected.gene_names[source_row]
            target_gene = undirected.gene_names[target_row]
            edges.setdefault(source_gene, {})[target_gene] = max(
                float(weight), edges.get(source_gene, {}).get(target_gene, 0.0)
            )
        return cls(edges=edges, source="graph")

    def covers(self, gene: str) -> bool:
        """Whether this source can place ``gene`` at all."""
        if self.vectors is not None:
            return gene in self.vectors
        assert self.edges is not None
        return gene in self.edges

    def similarity(self, gene: str, other: str) -> float:
        if self.vectors is not None:
            if gene not in self.vectors or other not in self.vectors:
                return 0.0
            return cosine_similarity(self.vectors[gene], self.vectors[other])
        assert self.edges is not None
        return float(self.edges.get(gene, {}).get(other, 0.0))

    def neighbours(
        self,
        gene: str,
        candidates: Sequence[str],
        k: int = 1,
        exclude_self: bool = True,
        min_similarity: float | None = None,
    ) -> list[tuple[str, float]]:
        """The ``k`` most similar candidates, most similar first.

        Ties are broken by gene symbol, so a fold is reproducible rather than dependent on dict
        order.
        """
        scored = [
            (other, self.similarity(gene, other))
            for other in candidates
            if not (exclude_self and other == gene)
        ]
        scored = [
            (other, score)
            for other, score in scored
            if score > 0.0 and (min_similarity is None or score >= min_similarity)
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]


class NearestPerturbationBaseline(PerturbationPredictor):
    """Add the effect of the ``k`` most similar training perturbations.

    Args:
        similarity: ``"effect"``, which is built from the training data at ``fit`` time, or a
            ready :class:`GeneSimilarity` for the ``"features"`` and ``"graph"`` sources, whose
            inputs are external assets this repository does not ship.
        k: How many neighbours to average. ``1`` is the baseline as usually stated and the most
            readable; a small ``k`` with similarity weighting is a stronger floor, since averaging
            a few related perturbations cancels some of the noise in any single one.
        weighting: ``"uniform"`` or ``"similarity"`` — weight each neighbour's effect by how
            similar it is.
        exclude_self: Leave the target gene out of its own neighbour list. Keep it ``True``:
            under leave-one-cell-line-out the gene usually *was* perturbed in the donor lines, so
            including it would make this baseline collapse into
            :class:`~geneflow.baselines.additive.AdditiveEffectBaseline` and stop answering the
            question it is here to answer. Set ``False`` deliberately to measure that collapse.
        min_similarity: Ignore neighbours below this score, rather than reaching for the least
            bad gene in the dataset.
        fallback: When no neighbour clears the bar — ``"global"`` for the average effect over
            all training perturbations, ``"zero"`` for no effect at all, ``"error"`` to stop.
        clip_min: Floor after the shift; see
            :class:`~geneflow.baselines.additive.AdditiveEffectBaseline`.
        pool: How a neighbour's effect is pooled over the lines that measured it.
        seed: Seed for resampling.
    """

    name = "nearest_neighbour"

    def __init__(
        self,
        similarity: GeneSimilarity | str = "effect",
        k: int = 1,
        weighting: str = "similarity",
        exclude_self: bool = True,
        min_similarity: float | None = None,
        fallback: str = "global",
        clip_min: float | None = None,
        pool: str = "mean",
        seed: int = 0,
    ) -> None:
        if isinstance(similarity, str) and similarity not in SIMILARITY_SOURCES:
            raise ValueError(
                f"unknown similarity {similarity!r}; expected one of {SIMILARITY_SOURCES} or a "
                "GeneSimilarity instance"
            )
        if isinstance(similarity, str) and similarity != "effect":
            raise ValueError(
                f"the {similarity!r} similarity needs its external asset: build a GeneSimilarity "
                "with from_vectors() (knowledge-layer embeddings) or from_graph() (STRING / "
                "CollecTRI) and pass it in"
            )
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        if weighting not in {"uniform", "similarity"}:
            raise ValueError(f"unknown weighting {weighting!r}")
        if fallback not in {"global", "zero", "error"}:
            raise ValueError(f"unknown fallback {fallback!r}")
        self.similarity = similarity
        self.k = k
        self.weighting = weighting
        self.exclude_self = exclude_self
        self.min_similarity = min_similarity
        self.fallback = fallback
        self.clip_min = clip_min
        self.pool = pool
        self.rng = np.random.default_rng(seed)
        self.gene_effects: dict[str, np.ndarray] = {}
        self.global_effect: np.ndarray | None = None
        self._similarity: GeneSimilarity | None = None

    @property
    def similarity_source(self) -> str:
        """Which similarity this run used, for the results table."""
        if isinstance(self.similarity, GeneSimilarity):
            return self.similarity.source
        return self.similarity

    def fit(self, data: PopulationData) -> NearestPerturbationBaseline:
        by_gene = data.effects_by_gene()
        if not by_gene:
            raise ValueError("no perturbed populations to transfer effects from")
        self.gene_effects = {gene: pooled_effect(by_gene, gene, self.pool) for gene in by_gene}
        self.global_effect = np.stack(list(self.gene_effects.values())).mean(axis=0)
        self._similarity = (
            GeneSimilarity.from_effects(data, self.pool)
            if isinstance(self.similarity, str)
            else self.similarity
        )
        return self

    def neighbours_of(self, target_gene: str) -> list[tuple[str, float]]:
        """The training perturbations this model would borrow from, and their weights."""
        if self._similarity is None:
            raise RuntimeError("fit() has not been called")
        return self._similarity.neighbours(
            target_gene,
            sorted(self.gene_effects),
            k=self.k,
            exclude_self=self.exclude_self,
            min_similarity=self.min_similarity,
        )

    def effect_for(self, target_gene: str) -> np.ndarray:
        """The shift this model would apply to ``target_gene``."""
        if self.global_effect is None or self._similarity is None:
            raise RuntimeError("fit() has not been called")
        neighbours = self.neighbours_of(target_gene)
        if not neighbours:
            if self.fallback == "error":
                reason = (
                    f"the {self.similarity_source!r} similarity has no vector for "
                    f"{target_gene!r}"
                    if not self._similarity.covers(target_gene)
                    else f"no training perturbation reached min_similarity for {target_gene!r}"
                )
                raise KeyError(reason)
            if self.fallback == "zero":
                return np.zeros_like(self.global_effect)
            return self.global_effect

        effects = np.stack([self.gene_effects[gene] for gene in (g for g, _ in neighbours)])
        if self.weighting == "uniform":
            return effects.mean(axis=0)
        weights = np.array([score for _, score in neighbours], dtype=np.float64)
        return (effects * weights[:, None]).sum(axis=0) / weights.sum()

    def predict(self, request: PredictionRequest) -> np.ndarray:
        control = resample(request.control, request.size, self.rng)
        effect = self.effect_for(request.target_gene).astype(np.float32)
        shifted = control.astype(np.float32) + effect
        if self.clip_min is not None:
            shifted = np.maximum(shifted, self.clip_min)
        return shifted
