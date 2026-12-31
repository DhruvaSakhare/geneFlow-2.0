"""The honest floor: predict the same average knockdown response for every gene.

Between the two baselines that were already here. ``control_mean`` predicts no change at all, and
``additive`` looks up the measured effect of *that specific gene* in the donor lines. This one
predicts an effect -- so it is not trivial the way predicting nothing is -- but the same effect
for every gene, ignoring which gene is being knocked down.

That makes it the control that renders the project's central claim falsifiable. Bilinear reaches
0.244 DE precision against control-mean's 0.018, a more than tenfold improvement, and it is
tempting to read that as gene knowledge contributing content. But most genes share a large common
knockdown response -- stress, cell cycle, ribosome -- and a model that predicted only that shared
response would also beat control-mean enormously while knowing nothing about any particular gene.
This baseline measures exactly that quantity. Whatever bilinear scores *above* this row is what
its gene knowledge is worth; whatever it scores below is the shared response.

By construction it must sit at or under chance on perturbation discrimination: every prediction is
identical, so the correct gene's rank among the others is decided by nothing but tie-breaking.
A discrimination meaningfully above chance here would mean something is wrong with the scorer, not
that a constant prediction is specific.

It is fitted on the training split only. Fitting the mean on the held-out perturbations would let
the floor see the answers, and a floor that has seen the answers is not a floor.
"""

from __future__ import annotations

import numpy as np

from geneflow.models.predictor import (
    ExperimentKey,
    PerturbationPredictor,
    PopulationData,
    PredictionRequest,
    resample,
)


class MeanEffectBaseline(PerturbationPredictor):
    """Adds the average training effect to the held-out context's control cells.

    Args:
        per_line: ``True`` averages within each cell line and uses the line's own mean where the
            requested line was seen in training, falling back to the global mean otherwise.
            ``False`` uses one global mean everywhere. The default is ``False``, because the
            question this baseline answers -- how much of a score is the shared response -- is
            cleanest when the prediction carries no context information either.
        seed: Seed for resampling control cells.
    """

    name = "mean_effect"

    def __init__(self, per_line: bool = False, seed: int = 0) -> None:
        self.per_line = per_line
        self.seed = seed
        self._global: np.ndarray | None = None
        self._by_line: dict[str, np.ndarray] = {}

    def fit(self, data: PopulationData) -> MeanEffectBaseline:
        """Average the measured effect over every training perturbation.

        Uses ``mean_effect``, so the average inherits the within-batch differencing the rest of
        the pipeline uses: an average of effects measured against pooled controls would carry the
        batch offsets this floor is supposed to be free of.
        """
        effects: list[np.ndarray] = []
        by_line: dict[str, list[np.ndarray]] = {}
        for key in data.experiments:
            effect = np.asarray(data.mean_effect(key), dtype=np.float64)
            effects.append(effect)
            by_line.setdefault(key.cell_line, []).append(effect)

        if not effects:
            raise ValueError(
                "mean_effect has no training perturbations to average; a floor fitted on nothing "
                "would predict the zero vector and silently become the control mean"
            )

        self._global = np.mean(effects, axis=0).astype(np.float32)
        self._by_line = {
            line: np.mean(values, axis=0).astype(np.float32) for line, values in by_line.items()
        }
        return self

    def effect_for(self, key: ExperimentKey) -> np.ndarray:
        """The predicted effect, which does not depend on ``key.target_gene`` at all.

        Present so the ablation harness and the scorer can read the effect directly, and so the
        fact that the gene is ignored is visible in the interface rather than buried.
        """
        if self._global is None:
            raise RuntimeError("mean_effect was not fitted")
        if self.per_line:
            return self._by_line.get(key.cell_line, self._global)
        return self._global

    def predict(self, request: PredictionRequest) -> np.ndarray:
        control = np.asarray(request.control, dtype=np.float32)
        if control.shape[0] == 0:
            raise ValueError(f"no control cells for {request.key}")
        rng = np.random.default_rng(self.seed)
        cells = resample(control, request.size, rng)
        return (cells + self.effect_for(request.key)).astype(np.float32)
