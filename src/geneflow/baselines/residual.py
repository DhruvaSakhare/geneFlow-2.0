"""Predict the common response first, then fit the knowledge layer on what is left over.

Dhruva's proposal: take the average effect, and let the information layer explain only the remaining
shift. It sounds like something a ridge with an intercept already does, and it is not.

A penalised fit shrinks its whole solution toward zero. If the model has to reproduce the common
response out of the gene features, the penalty applies to *that* part of the solution too -- so the
model spends capacity re-deriving the average and is punished for the capacity it spends. Making the
mean an explicit, unpenalised term leaves the penalty to act only on the gene-specific deviation,
which is the part that genuinely needs regularising.

It also makes a structural guarantee the plain arms do not have: with the gene-specific term shrunk
to nothing, this arm *becomes* the floor. It therefore cannot score below the floor, whereas the
plain linear and bilinear arms demonstrably do.

The subtraction happens on the perturbed cell matrices rather than on the computed effects, because
:meth:`PopulationData.mean_effect` averages per-batch differences: subtracting a constant from every
perturbed cell leaves each batch's own difference reduced by exactly that constant, so the residual
inherits the within-batch differencing instead of discarding it.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from geneflow.models.predictor import (
    ExperimentKey,
    PerturbationPredictor,
    PopulationData,
    PredictionRequest,
    resample,
)


class ResidualBaseline(PerturbationPredictor):
    """An inner arm fitted on the effect remaining after the mean is removed.

    Attributes:
        inner: The arm that explains the residual. Fitted on residual data, so its own ``fit`` is
            untouched -- this class changes what it is shown, not how it works.
        inner_effect: Reads the inner arm's predicted effect for one key. Needed because the arms
            disagree about this: ``MeanEffectBaseline.effect_for`` takes an ``ExperimentKey``,
            ``LinearEffectBaseline.effect_for`` takes ``target_gene`` as a string, and
            ``BilinearPredictor.effect_for`` takes ``gene``. Rather than guess at call time, the
            caller supplies the accessor and the disagreement stays visible here.
        per_line: Remove each line's own mean rather than one mean over every line. True by
            default, because a mean pooled across seven contexts is not the common response of any
            of them.
    """

    #: Set from the inner arm at construction, so a results table says "residual_bilinear" rather
    #: than a class name. PerturbationPredictor requires it and the scorer reads it; omitting it
    #: cost a five-fold run that had already finished its first layer.
    name = "residual"

    def __init__(
        self,
        inner: PerturbationPredictor,
        inner_effect: Callable[[PerturbationPredictor, ExperimentKey], np.ndarray | None],
        per_line: bool = True,
        seed: int = 0,
    ) -> None:
        self.inner = inner
        self.inner_effect = inner_effect
        self.name = f"residual_{getattr(inner, 'name', type(inner).__name__)}"
        self.per_line = per_line
        self.seed = seed
        self._global: np.ndarray | None = None
        self._by_line: dict[str, np.ndarray] = {}
        self.residual_fraction: float | None = None

    def fit(self, data: PopulationData) -> ResidualBaseline:
        """Remove the mean effect, fit the inner arm on the remainder.

        Also records :attr:`residual_fraction`, the residual variance as a share of the original.
        That number says how much of the signal the mean was absorbing, and without it a margin
        over the floor cannot be read: a residual holding 5% of the variance and one holding 80%
        are different problems, and the same score means different things in each.
        """
        effects = {key: np.asarray(data.mean_effect(key), np.float64) for key in data.experiments}
        if not effects:
            raise ValueError(
                "nothing to fit: the residual arm needs training perturbations to average, and "
                "with none the mean term and the residual are both undefined"
            )

        by_line: dict[str, list[np.ndarray]] = {}
        for key, effect in effects.items():
            by_line.setdefault(key.cell_line, []).append(effect)
        self._global = np.mean(list(effects.values()), axis=0).astype(np.float32)
        self._by_line = {
            line: np.mean(values, axis=0).astype(np.float32) for line, values in by_line.items()
        }

        residual_perturbed = {
            key: (matrix - self._mean_for(key)).astype(np.float32)
            for key, matrix in data.perturbed.items()
        }
        residual = PopulationData(
            control=data.control,
            perturbed=residual_perturbed,
            feature_names=list(data.feature_names),
            control_batch=data.control_batch,
            perturbed_batch=data.perturbed_batch,
        )

        original = float(np.var(np.stack(list(effects.values()))))
        remaining = float(
            np.var(np.stack([effect - self._mean_for(key) for key, effect in effects.items()]))
        )
        self.residual_fraction = remaining / original if original > 0 else float("nan")

        self.inner.fit(residual)
        return self

    def _mean_for(self, key: ExperimentKey) -> np.ndarray:
        if self._global is None:
            raise RuntimeError("the residual arm was not fitted")
        if self.per_line:
            return self._by_line.get(key.cell_line, self._global)
        return self._global

    def effect_for(self, key: ExperimentKey) -> np.ndarray:
        """The mean effect plus whatever the inner arm makes of the residual.

        A ``None`` from the inner arm -- its way of saying the gene has no embedding -- contributes
        nothing rather than propagating, so an uncovered gene falls back to exactly the floor
        instead of to an error or a zero prediction.
        """
        mean = self._mean_for(key)
        extra = self.inner_effect(self.inner, key)
        if extra is None:
            return mean
        return (mean + np.asarray(extra, dtype=np.float32)).astype(np.float32)

    def predict(self, request: PredictionRequest) -> np.ndarray:
        control = np.asarray(request.control, dtype=np.float32)
        if control.shape[0] == 0:
            raise ValueError(f"no control cells for {request.key}")
        rng = np.random.default_rng(self.seed)
        cells = resample(control, request.size, rng)
        return (cells + self.effect_for(request.key)).astype(np.float32)


def effect_by_target_gene(
    inner: PerturbationPredictor, key: ExperimentKey
) -> np.ndarray | None:
    """Accessor for arms whose ``effect_for`` takes the gene symbol (linear, bilinear)."""
    return inner.effect_for(key.target_gene)  # type: ignore[arg-type]


def effect_by_key(inner: PerturbationPredictor, key: ExperimentKey) -> np.ndarray | None:
    """Accessor for arms whose ``effect_for`` takes the whole key (mean_effect)."""
    return inner.effect_for(key)  # type: ignore[arg-type]
