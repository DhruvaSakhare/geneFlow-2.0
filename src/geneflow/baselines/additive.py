"""Additive perturbation effects: control cells plus a learned shift.

Both models here assume the knockdown adds the same vector to every cell, so all they can learn
is what that vector is:

* :class:`AdditiveEffectBaseline` looks the gene up. It needs the gene to have been measured
  somewhere in the training data, which is exactly the leave-one-cell-line-out setting: the
  target gene was knocked down in the donor lines, just not in the held-out one. **This is the
  baseline geneFlow has to beat to have a thesis.** If transporting a context's controls along a
  conditioned velocity field does no better than carrying the gene's average effect over from the
  donor lines, then the cell-line conditioning is doing nothing and the poster's claim about
  context transfer is unsupported.
* :class:`LinearEffectBaseline` regresses the effect onto a feature vector of the target gene —
  one of the same knowledge layers the full model conditions on. It therefore also predicts genes
  that were never perturbed in training, which the lookup cannot, and it is the right floor for
  the held-out-perturbation protocol on KOLF2.1J.

Neither model has any cell-level structure: the predicted population is the control population
rigidly translated, so its shape and spread are the control's. A distributional metric sees that
immediately, which is the respect in which flow matching is supposed to be different.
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


def _apply_effect(
    control: np.ndarray, effect: np.ndarray, clip_min: float | None
) -> np.ndarray:
    shifted = control.astype(np.float32) + effect.astype(np.float32)
    if clip_min is not None:
        shifted = np.maximum(shifted, clip_min)
    return shifted


class AdditiveEffectBaseline(PerturbationPredictor):
    """Add the target gene's mean effect, pooled over the cell lines that measured it.

    Args:
        pool: ``"mean"`` or ``"median"`` over the donor lines' effects for that gene.
        shrinkage: Pull each gene's effect towards the average effect of *all* perturbations,
            by this weight in ``[0, 1]``. ``0`` is the plain lookup. A little shrinkage is a
            fairer floor than none when a gene was measured in only one donor line, because that
            single noisy effect would otherwise be taken at face value; it also makes explicit
            how much of the baseline is a generic CRISPRi stress response rather than
            gene-specific signal.
        fallback: What to do for a gene with no training effect — ``"global"`` uses the average
            effect over all experiments, ``"zero"`` degenerates to
            :class:`~geneflow.baselines.control_mean.ControlMeanBaseline`, ``"error"`` raises.
            ``"global"`` keeps a run going and is honest about what it did; ``"error"`` is the
            right choice when every test gene is supposed to be covered and silence would hide a
            split bug.
        clip_min: Floor applied after the shift. Set ``0.0`` in count or log-count space, where a
            negative value is meaningless; leave ``None`` for z-scored data such as KOLF2.1J,
            where negatives are the point.
        seed: Seed for resampling.
    """

    name = "additive"

    def __init__(
        self,
        pool: str = "mean",
        shrinkage: float = 0.0,
        fallback: str = "global",
        clip_min: float | None = None,
        seed: int = 0,
    ) -> None:
        if pool not in {"mean", "median"}:
            raise ValueError(f"unknown pool {pool!r}; expected 'mean' or 'median'")
        if not 0.0 <= shrinkage <= 1.0:
            raise ValueError(f"shrinkage must be in [0, 1], got {shrinkage}")
        if fallback not in {"global", "zero", "error"}:
            raise ValueError(
                f"unknown fallback {fallback!r}; expected 'global', 'zero' or 'error'"
            )
        self.pool = pool
        self.shrinkage = float(shrinkage)
        self.fallback = fallback
        self.clip_min = clip_min
        self.rng = np.random.default_rng(seed)
        self.gene_effects: dict[str, np.ndarray] = {}
        self.global_effect: np.ndarray | None = None

    def fit(self, data: PopulationData) -> AdditiveEffectBaseline:
        by_gene = data.effects_by_gene()
        if not by_gene:
            raise ValueError("no perturbed populations to learn effects from")
        self.gene_effects = {
            gene: pooled_effect(by_gene, gene, self.pool) for gene in by_gene
        }
        self.global_effect = np.stack(list(self.gene_effects.values())).mean(axis=0)
        if self.shrinkage:
            self.gene_effects = {
                gene: (1.0 - self.shrinkage) * effect + self.shrinkage * self.global_effect
                for gene, effect in self.gene_effects.items()
            }
        return self

    def effect_for(self, target_gene: str) -> np.ndarray:
        """The shift this model would apply to ``target_gene``."""
        if self.global_effect is None:
            raise RuntimeError("fit() has not been called")
        effect = self.gene_effects.get(target_gene)
        if effect is not None:
            return effect
        if self.fallback == "error":
            raise KeyError(
                f"{target_gene!r} was never perturbed in the training data; pass "
                "fallback='global' to use the average effect instead"
            )
        if self.fallback == "zero":
            return np.zeros_like(self.global_effect)
        return self.global_effect

    def predict(self, request: PredictionRequest) -> np.ndarray:
        control = resample(request.control, request.size, self.rng)
        return _apply_effect(control, self.effect_for(request.target_gene), self.clip_min)


class LinearEffectBaseline(PerturbationPredictor):
    """Ridge regression from a target-gene feature vector onto the mean effect.

    One linear map ``effect ≈ W x_gene + b`` fitted over every training experiment, where
    ``x_gene`` is a knowledge-layer embedding of the knocked-down gene — ESM-C, SPACE, GO,
    DepMap, or several concatenated. Since the effects are already control-subtracted per line,
    the cell line does not enter the design matrix, and the model is deliberately blind to
    context: that is what makes it a floor for the conditioning rather than a competitor to it.

    Its value is coverage. The lookup baseline has nothing to say about a gene it never saw,
    whereas this one predicts from sequence or annotation alone, which is the held-out-
    perturbation question KOLF2.1J asks. Read it as the answer to "how much of the response is
    predictable from what is already known about the gene, with no cellular model at all".

    Args:
        alpha: Ridge penalty. Needed, not optional: the feature dimension (960 for ESM-C) is
            usually of the same order as the number of training experiments, so the unpenalised
            fit interpolates.
        standardise: Centre and scale each feature over the training genes. Keeps one
            wide-ranging coordinate from absorbing the penalty budget.
        fallback: For a gene with no feature vector — ``"global"``, ``"zero"`` or ``"error"``,
            as in :class:`AdditiveEffectBaseline`. The knowledge layers each miss a different
            slice of target genes, so this is a real case, not a guard.
        clip_min: As in :class:`AdditiveEffectBaseline`.
        seed: Seed for resampling.
    """

    name = "linear"

    def __init__(
        self,
        alpha: float = 1.0,
        standardise: bool = True,
        fallback: str = "global",
        clip_min: float | None = None,
        seed: int = 0,
    ) -> None:
        if alpha < 0:
            raise ValueError(f"alpha must be non-negative, got {alpha}")
        if fallback not in {"global", "zero", "error"}:
            raise ValueError(
                f"unknown fallback {fallback!r}; expected 'global', 'zero' or 'error'"
            )
        self.alpha = float(alpha)
        self.standardise = standardise
        self.fallback = fallback
        self.clip_min = clip_min
        self.rng = np.random.default_rng(seed)
        self.gene_features: dict[str, np.ndarray] = {}
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None
        self.global_effect: np.ndarray | None = None
        self._centre: np.ndarray | None = None
        self._scale: np.ndarray | None = None

    def fit(
        self,
        data: PopulationData,
        gene_features: Mapping[str, np.ndarray] | None = None,
    ) -> LinearEffectBaseline:
        """Fit the map.

        Args:
            data: Training populations.
            gene_features: ``{gene: vector}`` for the target genes. Required on the first call;
                reused afterwards, so a refit on another fold needs only ``data``.
        """
        if gene_features is not None:
            self.gene_features = {
                gene: np.asarray(vector, dtype=np.float64).reshape(-1)
                for gene, vector in gene_features.items()
            }
        if not self.gene_features:
            raise ValueError(
                "LinearEffectBaseline needs per-gene feature vectors; pass gene_features= from "
                "a conditioning source such as ESMCSequence or SPACEEmbedding"
            )

        by_gene = data.effects_by_gene()
        genes = [gene for gene in sorted(by_gene) if gene in self.gene_features]
        if not genes:
            raise ValueError(
                "none of the training target genes have feature vectors; check that the "
                "conditioning source and the data use the same gene symbols"
            )
        targets = np.stack([pooled_effect(by_gene, gene, "mean") for gene in genes])
        self.global_effect = np.stack(
            [pooled_effect(by_gene, gene, "mean") for gene in sorted(by_gene)]
        ).mean(axis=0)

        design = np.stack([self.gene_features[gene] for gene in genes])
        if self.standardise:
            self._centre = design.mean(axis=0)
            scale = design.std(axis=0)
            self._scale = np.where(scale > 0, scale, 1.0)
            design = (design - self._centre) / self._scale
        else:
            self._centre = None
            self._scale = None

        self.intercept_ = targets.mean(axis=0)
        centred_targets = targets - self.intercept_
        n_features = design.shape[1]
        gram = design.T @ design + self.alpha * np.eye(n_features)
        self.coef_ = np.linalg.solve(gram, design.T @ centred_targets)
        return self

    def effect_for(self, target_gene: str) -> np.ndarray:
        """The predicted shift for ``target_gene``."""
        if self.coef_ is None or self.intercept_ is None or self.global_effect is None:
            raise RuntimeError("fit() has not been called")
        features = self.gene_features.get(target_gene)
        if features is None:
            if self.fallback == "error":
                raise KeyError(
                    f"no feature vector for {target_gene!r}; the knowledge layer does not cover "
                    "it. Pass fallback='global' to fall back to the average effect"
                )
            if self.fallback == "zero":
                return np.zeros_like(self.global_effect)
            return self.global_effect
        if self._centre is not None and self._scale is not None:
            features = (features - self._centre) / self._scale
        return features @ self.coef_ + self.intercept_

    def predict(self, request: PredictionRequest) -> np.ndarray:
        control = resample(request.control, request.size, self.rng)
        return _apply_effect(control, self.effect_for(request.target_gene), self.clip_min)
