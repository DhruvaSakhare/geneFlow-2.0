"""The residual arm: mean first, knowledge layer on what is left.

The claim being tested is structural rather than numerical. Fitting the layer on the residual is not
the same as fitting it on the raw effect with an intercept, because a penalised fit shrinks the
whole solution -- including whatever part of it reproduces the common response.
"""

from __future__ import annotations

import numpy as np
import pytest

from geneflow.baselines.mean_effect import MeanEffectBaseline
from geneflow.baselines.residual import (
    ResidualBaseline,
    effect_by_key,
)
from geneflow.models.predictor import ExperimentKey, PopulationData, PredictionRequest


def _data(effects: dict[str, np.ndarray], line: str = "L1", n: int = 12) -> PopulationData:
    """Populations whose measured effect is exactly what is asked for."""
    n_genes = len(next(iter(effects.values())))
    control = np.zeros((n, n_genes), dtype=np.float32)
    perturbed = {
        ExperimentKey(cell_line=line, target_gene=gene): np.tile(
            np.asarray(effect, np.float32), (n, 1)
        )
        for gene, effect in effects.items()
    }
    return PopulationData(
        control={line: control},
        perturbed=perturbed,
        feature_names=[f"G{i}" for i in range(n_genes)],
    )


def test_with_an_inner_arm_that_learns_nothing_the_residual_arm_is_exactly_the_floor() -> None:
    """The structural guarantee: shrink the gene-specific term to nothing and this IS the floor.

    That is what makes the arm unable to score below the floor, which the plain linear and bilinear
    arms demonstrably can.
    """

    class LearnsNothing(MeanEffectBaseline):
        def effect_for(self, key: ExperimentKey) -> np.ndarray:  # type: ignore[override]
            return np.zeros_like(super().effect_for(key))

    effects = {"A": np.array([1.0, 2.0, 3.0]), "B": np.array([3.0, 0.0, 1.0])}
    data = _data(effects)
    key = ExperimentKey(cell_line="L1", target_gene="A")

    floor = MeanEffectBaseline(per_line=True).fit(data)
    arm = ResidualBaseline(LearnsNothing(), effect_by_key, per_line=True).fit(data)

    np.testing.assert_allclose(arm.effect_for(key), floor.effect_for(key), rtol=1e-6)


def test_the_inner_arm_sees_the_effect_with_the_mean_removed() -> None:
    """The subtraction is the whole mechanism, so assert it rather than trusting it."""
    seen: dict[str, np.ndarray] = {}

    class Recorder(MeanEffectBaseline):
        def fit(self, data: PopulationData) -> Recorder:  # type: ignore[override]
            for key in data.experiments:
                seen[key.target_gene] = np.asarray(data.mean_effect(key), np.float64)
            return super().fit(data)

    effects = {"A": np.array([1.0, 2.0, 3.0]), "B": np.array([3.0, 0.0, 1.0])}
    data = _data(effects)
    ResidualBaseline(Recorder(), effect_by_key, per_line=True).fit(data)

    mean = np.mean([effects["A"], effects["B"]], axis=0)
    np.testing.assert_allclose(seen["A"], effects["A"] - mean, atol=1e-5)
    np.testing.assert_allclose(seen["B"], effects["B"] - mean, atol=1e-5)


def test_the_residual_fraction_reports_how_much_the_mean_absorbed() -> None:
    """A margin over the floor cannot be read without knowing how much signal is left to explain.

    Two genes with identical effects leave no residual at all; the fraction must say so.
    """
    # Identical ACROSS perturbations but varying across genes: there is variance for the mean to
    # absorb, and it absorbs all of it. (Effects identical across both would leave zero variance
    # to begin with, and the fraction is then undefined rather than zero -- which is why this case
    # is written with structure in it.)
    same = {"A": np.array([1.0, 2.0, 3.0]), "B": np.array([1.0, 2.0, 3.0])}
    arm = ResidualBaseline(MeanEffectBaseline(), effect_by_key).fit(_data(same))
    assert arm.residual_fraction == pytest.approx(0.0, abs=1e-6)

    flat = {"A": np.array([2.0, 2.0, 2.0]), "B": np.array([2.0, 2.0, 2.0])}
    arm = ResidualBaseline(MeanEffectBaseline(), effect_by_key).fit(_data(flat))
    assert np.isnan(arm.residual_fraction), "no variance at all leaves the fraction undefined"

    spread = {"A": np.array([5.0, 0.0, 0.0]), "B": np.array([0.0, 5.0, 0.0])}
    arm = ResidualBaseline(MeanEffectBaseline(), effect_by_key).fit(_data(spread))
    assert arm.residual_fraction > 0.5, "half the variance is gene-specific here"


def test_an_uncovered_gene_falls_back_to_the_floor_rather_than_to_zero() -> None:
    """``None`` from the inner arm means "no embedding for this gene", not "no effect".

    Propagating it, or treating it as zero, would make an uncovered gene score worse than the floor
    for a reason that has nothing to do with the biology.
    """

    def nothing_known(inner, key):  # noqa: ANN001, ARG001
        return None

    effects = {"A": np.array([1.0, 2.0, 3.0]), "B": np.array([3.0, 0.0, 1.0])}
    data = _data(effects)
    key = ExperimentKey(cell_line="L1", target_gene="A")

    floor = MeanEffectBaseline(per_line=True).fit(data)
    arm = ResidualBaseline(MeanEffectBaseline(), nothing_known, per_line=True).fit(data)

    np.testing.assert_allclose(arm.effect_for(key), floor.effect_for(key), rtol=1e-6)


def test_per_line_removes_each_line_s_own_mean() -> None:
    """A mean pooled over several contexts is not the common response of any one of them."""
    line_a = _data({"A": np.array([10.0, 10.0])}, line="L1")
    line_b = _data({"B": np.array([0.0, 0.0])}, line="L2")
    data = PopulationData(
        control={**line_a.control, **line_b.control},
        perturbed={**line_a.perturbed, **line_b.perturbed},
        feature_names=line_a.feature_names,
    )

    pooled = ResidualBaseline(MeanEffectBaseline(), effect_by_key, per_line=False).fit(data)
    split = ResidualBaseline(MeanEffectBaseline(), effect_by_key, per_line=True).fit(data)
    key = ExperimentKey(cell_line="L1", target_gene="A")

    np.testing.assert_allclose(split._mean_for(key), [10.0, 10.0], rtol=1e-6)
    np.testing.assert_allclose(pooled._mean_for(key), [5.0, 5.0], rtol=1e-6)


def test_predicting_adds_the_effect_to_resampled_controls() -> None:
    """Same construction as every other arm, so the numbers stay comparable."""
    effects = {"A": np.array([1.0, 2.0, 3.0]), "B": np.array([3.0, 0.0, 1.0])}
    data = _data(effects)
    arm = ResidualBaseline(MeanEffectBaseline(), effect_by_key, per_line=True).fit(data)

    request = PredictionRequest(
        cell_line="L1",
        target_gene="A",
        control=np.zeros((5, 3), dtype=np.float32),
        n_cells=7,
    )
    out = arm.predict(request)
    assert out.shape == (7, 3)
    np.testing.assert_allclose(out[0], arm.effect_for(data.experiments[0]), rtol=1e-5)


def test_fitting_on_nothing_is_refused() -> None:
    """With no training perturbations both the mean and the residual are undefined."""
    empty = PopulationData(
        control={"L1": np.zeros((4, 3), np.float32)}, perturbed={}, feature_names=["A", "B", "C"]
    )
    with pytest.raises(ValueError, match="nothing to fit"):
        ResidualBaseline(MeanEffectBaseline(), effect_by_key).fit(empty)


def test_the_arm_carries_a_name_naming_its_inner_arm() -> None:
    """PerturbationPredictor requires ``name`` and the scorer reads it.

    Omitting it cost a five-fold run that had already completed its first layer, so this is pinned
    rather than left to the next person to rediscover.
    """
    arm = ResidualBaseline(MeanEffectBaseline(), effect_by_key)
    assert arm.name == "residual_mean_effect"
