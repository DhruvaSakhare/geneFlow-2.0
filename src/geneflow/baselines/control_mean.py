"""The floor: predict that the knockdown did nothing.

Worth stating plainly because it is easy to forget how high this floor is. Most of a cell's
transcriptome is unchanged by knocking down one gene, so a model that returns the control
population scores well on anything measuring whether the predicted *population* resembles the
observed one — Wasserstein, MMD, overall correlation of profiles. What it cannot do is score
above zero on anything measuring the *effect*, because its predicted effect is exactly the zero
vector, and it sits at chance on perturbation discrimination by construction.

That contrast is the reason the project reports population metrics and effect metrics side by
side, and it is the single most useful number in the results table: any population-level score
this baseline matches is a score that says nothing about perturbation response.
"""

from __future__ import annotations

import numpy as np

from geneflow.models.predictor import (
    PerturbationPredictor,
    PopulationData,
    PredictionRequest,
    resample,
)


class ControlMeanBaseline(PerturbationPredictor):
    """Returns the context's own control cells, unchanged.

    Args:
        mode: ``"cells"`` passes the control cells through, keeping the population's real
            cell-to-cell spread. ``"mean"`` returns the control *mean* in every row, a population
            with no spread at all — which is what the name of this baseline literally says, and
            which the distributional metrics punish hard. ``"cells"`` is the honest floor and the
            default; ``"mean"`` is kept because it shows how much of a distributional score is
            spread rather than location.
        seed: Seed for resampling when a request asks for a different number of cells.
    """

    name = "control_mean"

    def __init__(self, mode: str = "cells", seed: int = 0) -> None:
        if mode not in {"cells", "mean"}:
            raise ValueError(f"unknown mode {mode!r}; expected 'cells' or 'mean'")
        self.mode = mode
        self.rng = np.random.default_rng(seed)

    def fit(self, data: PopulationData) -> ControlMeanBaseline:
        """Nothing to learn. Present so that this baseline runs through the same loop."""
        return self

    def predict(self, request: PredictionRequest) -> np.ndarray:
        control = np.asarray(request.control, dtype=np.float32)
        if control.shape[0] == 0:
            raise ValueError(f"no control cells for {request.key}")
        if self.mode == "mean":
            return np.tile(control.mean(axis=0), (request.size, 1)).astype(np.float32)
        return resample(control, request.size, self.rng)
