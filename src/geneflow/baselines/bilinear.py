"""A closed-form bilinear predictor over gene-knowledge embeddings.

This is the form SLIM uses (`github.com/RasmussenLab/SLIM`, Rasmussen's lab at DTU, MIT):

    Y = G @ W @ P.T + b

with ``G`` a basis of the training effect matrix, ``P`` the per-gene knowledge embedding, ``b`` a
per-gene bias, and ``W`` solved **in closed form** by ridge rather than by gradient descent:

    W = (G'G + lambda I)^-1 G' Y P (P'P + lambda I)^-1

At the default ``rank=10`` over a 64-dim STRING embedding that is 640 parameters and a few seconds
of linear algebra, against geneFlow's millions and an hour of A100.

**This is our reimplementation of the published form, not SLIM itself.** Their repository is a
package with its own basis options, bias options, an optional MLP solver and a cell-generation
scaffold; what is here is the core estimator behind our own `PerturbationPredictor` interface, so
that it is scored by the same code, on the same genes, with the same cells as every other row of
our table. Do not label its numbers "SLIM" in anything we publish without running their code:
call it what it is, a bilinear ridge over the same embedding. The point of having it is that it
answers the question their paper raises -- does a tiny closed-form model over gene knowledge beat
the flow model -- in our own protocol, rather than by quoting their numbers next to ours, which
would compare different gene sets, splits and metrics.

Why it belongs in the thesis rather than only as a check: it is simultaneously the linear floor
and the bilinear arm. It tests whether gene knowledge and cell context *interact* -- a bilinear
term is exactly an interaction -- against an additive model that lets them only sum. If the
bilinear form wins, cross-attention has a target to beat; if it also matches cross-attention,
then attention over a handful of tokens was never doing more than a learned blend.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from geneflow.models.predictor import (
    PerturbationPredictor,
    PopulationData,
    PredictionRequest,
    pooled_effect,
    resample,
)

BASES = ("pca", "identity")

#: What to do with a gene the embedding does not cover.
FALLBACKS = ("error", "bias")


def solve_bilinear(
    basis: np.ndarray,
    embeddings: np.ndarray,
    effects: np.ndarray,
    ridge: float,
) -> np.ndarray:
    """``W`` minimising ``||basis @ W @ embeddings.T - effects||^2`` with ridge on both sides.

    Args:
        basis: ``(n_features, rank)``, the gene-space basis ``G``.
        embeddings: ``(n_perturbations, n_embedding)``, the knowledge matrix ``P``.
        effects: ``(n_features, n_perturbations)``, observed effect per training perturbation.
        ridge: The ``lambda`` of the regularisation, applied to both Gram matrices.

    Returns:
        ``(rank, n_embedding)``.
    """
    if ridge < 0:
        raise ValueError(f"ridge must not be negative, got {ridge}")
    if effects.shape != (basis.shape[0], embeddings.shape[0]):
        raise ValueError(
            f"effects has shape {effects.shape}, expected "
            f"({basis.shape[0]}, {embeddings.shape[0]}) from the basis and embeddings"
        )
    left_gram = basis.T @ basis + ridge * np.eye(basis.shape[1])
    right_gram = embeddings.T @ embeddings + ridge * np.eye(embeddings.shape[1])
    # solve() rather than inv(): the Gram matrices are small but can be badly conditioned when the
    # embedding has near-duplicate columns, and inverting one amplifies that for no gain.
    middle = basis.T @ effects @ embeddings
    return np.linalg.solve(left_gram, np.linalg.solve(right_gram.T, middle.T).T)


class BilinearPredictor(PerturbationPredictor):
    """Predict a perturbation's effect from its knowledge embedding, bilinearly.

    Args:
        gene_features: ``{gene: vector}``, the knowledge embedding ``P`` is read from. A gene with
            no entry cannot be predicted and is reported rather than quietly given the bias: a
            silent fallback to "no change" would make coverage look like performance.
        rank: Columns of the basis. The published default is 10.
        ridge: Regularisation on both Gram matrices.
        basis: ``"pca"`` for the principal components of the training effect matrix, ``"identity"``
            to skip the projection and regress in full gene space.
        fallback: What to do with a gene the embedding does not cover. ``"error"`` refuses it, so
            an uncovered gene can never be reported as a prediction; ``"bias"`` returns the
            training-mean effect, which is what SLIM itself does (``zero_fill=True``). Both are
            worth running: refusal gives a headline table where every row predicted every gene it
            is scored on, and the fallback gives a table over all 303 where the cost of not
            covering a gene is visible instead of assumed. They are not interchangeable, and a
            number from one must never be put in a row beside a number from the other.
        seed: For the cell resampling only; the fit itself is deterministic.
    """

    name = "bilinear"

    def __init__(
        self,
        gene_features: Mapping[str, np.ndarray],
        rank: int = 10,
        ridge: float = 1.0,
        basis: str = "pca",
        fallback: str = "error",
        seed: int = 0,
    ) -> None:
        if basis not in BASES:
            raise ValueError(f"unknown basis {basis!r}; expected one of {BASES}")
        if fallback not in FALLBACKS:
            raise ValueError(f"unknown fallback {fallback!r}; expected one of {FALLBACKS}")
        if rank < 1:
            raise ValueError(f"rank must be at least 1, got {rank}")
        self.gene_features = {
            str(k): np.asarray(v, dtype=np.float64) for k, v in gene_features.items()
        }
        if not self.gene_features:
            raise ValueError(
                "bilinear needs gene features; with none there is nothing to regress on"
            )
        self.rank = rank
        self.ridge = ridge
        self.basis = basis
        self.fallback = fallback
        self.seed = seed
        self._weights: np.ndarray | None = None
        self._basis: np.ndarray | None = None
        self._bias: np.ndarray | None = None
        self._trained_genes: list[str] = []

    # ------------------------------------------------------------------ fit

    def fit(self, data: PopulationData) -> BilinearPredictor:
        """Solve for ``W`` on the training perturbations that have an embedding."""
        by_gene = data.effects_by_gene()
        genes = sorted(g for g in by_gene if g in self.gene_features)
        if len(genes) < 2:
            raise ValueError(
                f"bilinear needs at least two training perturbations with an embedding; got "
                f"{len(genes)} of {len(by_gene)}. Check that the feature file and the data use "
                "the same gene symbols."
            )
        effects = []
        for gene in genes:
            pooled = pooled_effect(by_gene, gene)
            if pooled is None:  # pragma: no cover - effects_by_gene does not yield empties
                continue
            effects.append(np.asarray(pooled, dtype=np.float64))
        matrix = np.stack(effects, axis=1)  # (n_features, n_perturbations)
        embeddings = np.stack([self.gene_features[g] for g in genes])  # (n_perturbations, n_emb)

        # The bias is part of the model, exactly as SLIM's `Y = G W P.T + b` has it, not merely a
        # fallback for uncovered genes. Getting this wrong is what made the first version of this
        # class useless: the basis was fitted on centred effects, so it spanned no mean direction,
        # while W was solved against uncentred effects and the prediction had no intercept. The
        # model was therefore asked to reproduce the average knockdown response using a basis that
        # could not represent it. It scored delta_pearson 0.01 at every rank from 2 to 64 -- the
        # flatness of that sweep is what exposed it, since a rank bottleneck would have shown a
        # trend.
        self._bias = matrix.mean(axis=1)
        centred = matrix - self._bias[:, None]

        if self.basis == "pca":
            # Components of the effect matrix, not of expression: the model predicts effects, and a
            # basis fitted on expression would spend its rank on the mean profile.
            rank = min(self.rank, min(centred.shape))
            left, _, _ = np.linalg.svd(centred, full_matrices=False)
            self._basis = left[:, :rank]
        else:
            self._basis = np.eye(matrix.shape[0])

        # Solved against the centred effects, so the basis and the target agree about where zero
        # is; the mean is added back in `effect_for`.
        self._weights = solve_bilinear(self._basis, embeddings, centred, self.ridge)
        self._trained_genes = genes
        return self

    # -------------------------------------------------------------- predict

    def effect_for(self, gene: str) -> np.ndarray | None:
        """The predicted effect vector for ``gene``, or ``None`` if it has no embedding."""
        if self._weights is None or self._basis is None:
            raise RuntimeError("fit the predictor before asking it for an effect")
        vector = self.gene_features.get(gene)
        if vector is None:
            return None
        if self._bias is None:  # pragma: no cover - set together with the weights
            raise RuntimeError("fit the predictor before asking it for an effect")
        return self._bias + self._basis @ self._weights @ vector

    def predict(self, request: PredictionRequest) -> np.ndarray:
        """The context's own control cells, shifted by the predicted effect.

        Transfer is additive, as in :mod:`geneflow.baselines.additive`: the context supplies its
        baseline and the model supplies the response, so a line's own expression level is never
        something the embedding has to encode.
        """
        effect = self.effect_for(request.target_gene)
        if effect is None and self.fallback == "bias":
            if self._bias is None:
                raise RuntimeError("fit the predictor before asking it to predict")
            effect = self._bias
        if effect is None:
            raise KeyError(
                f"no embedding for {request.target_gene!r}, so the bilinear model cannot place it. "
                "Coverage is a property of the feature file, and filling in a zero here would "
                "report 'predicts no change' as if it were a prediction."
            )
        rng = np.random.default_rng(self.seed)
        controls = resample(request.control, request.size, rng)
        return np.asarray(controls, dtype=np.float32) + effect.astype(np.float32)
