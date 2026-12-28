"""The calibrated evaluation end to end, on synthetic data whose answer is known in advance.

The metric unit tests pin the arithmetic. These pin the *experiment*: that the controls are built
without leakage, that DRF says "calibrated" where a metric genuinely separates an informed
predictor from an uninformative one, and that it says "miscalibrated" where it does not.

The synthetic generator is the point of this file. It makes a population where the ratio of
perturbation signal to sampling noise is a knob, so the two regimes the paper describes can be
produced on demand and the measurement checked against a regime that was chosen rather than
discovered. Without that, a DRF of 0.03 on a real cell line is uninterpretable — it could as
easily be a broken implementation as a flat benchmark.
"""

from __future__ import annotations

import numpy as np
import pytest

from geneflow.evaluation.calibration import (
    aggregate,
    build_context,
)


def synthetic_line(
    n_perturbations: int = 24,
    n_genes: int = 120,
    n_affected: int = 8,
    n_cells: int = 60,
    effect_size: float = 3.0,
    noise: float = 1.0,
    seed: int = 0,
):
    """A cell line where each perturbation moves a handful of genes by ``effect_size``.

    Returns ``(held_out, training_profiles, control, feature_names, effects)``. ``effect_size``
    against ``noise`` is the knob: at 3.0/1.0 the perturbation is far larger than the sampling
    noise in a mean over 30 cells, and at 0.05/1.0 it is far smaller.
    """
    rng = np.random.default_rng(seed)
    base = rng.normal(loc=5.0, scale=1.0, size=n_genes)
    control = base + rng.normal(scale=noise, size=(200, n_genes))

    held_out: dict[str, np.ndarray] = {}
    effects: dict[str, np.ndarray] = {}
    for i in range(n_perturbations):
        effect = np.zeros(n_genes)
        moved = rng.choice(n_genes, size=n_affected, replace=False)
        effect[moved] = rng.normal(scale=effect_size, size=n_affected)
        effects[f"G{i:03d}"] = effect
        held_out[f"G{i:03d}"] = base + effect + rng.normal(
            scale=noise, size=(n_cells, n_genes)
        )

    # Training perturbations are a separate draw from the same process, so the mean baseline is a
    # genuine negative control rather than an average that happens to contain the answers.
    training_profiles: dict[str, np.ndarray] = {}
    for i in range(80):
        effect = np.zeros(n_genes)
        moved = rng.choice(n_genes, size=n_affected, replace=False)
        effect[moved] = rng.normal(scale=effect_size, size=n_affected)
        training_profiles[f"T{i:03d}"] = base + effect + rng.normal(
            scale=noise / np.sqrt(n_cells), size=n_genes
        )

    return held_out, training_profiles, control, [f"g{j}" for j in range(n_genes)], effects


def build(**kwargs):
    held_out, training, control, names, effects = synthetic_line(**kwargs)
    context = build_context(
        "SYNTH", held_out, training, control, names, reference=list(held_out.values()), seed=0
    )
    return context, effects


# ------------------------------------------------------------------- the controls are honest


def test_the_ground_truth_half_is_never_the_duplicate_half():
    """The leak that would make every number here meaningless, tested directly.

    If the two halves shared cells the duplicate would be scored partly against itself, which is
    exactly the bug that inflated H1's split-half ceiling earlier in this project.
    """
    held_out, training, control, names, _ = synthetic_line(n_perturbations=6, n_cells=40)
    # Tag each cell with its own identity in an unused gene column so the halves can be traced.
    for i, gene in enumerate(sorted(held_out)):
        held_out[gene] = held_out[gene].copy()
        held_out[gene][:, 0] = np.arange(held_out[gene].shape[0]) + 1000 * i

    context = build_context("SYNTH", held_out, training, control, names, seed=0)
    for gene, reference in context.perturbations.items():
        cells = held_out[gene][:, 0]
        n = cells.shape[0]
        # The two halves' means over the tag column must reconstruct the whole population's sum.
        total = cells.sum()
        halves = reference.truth[0] * (n - n // 2) + reference.duplicate[0] * (n // 2)
        assert halves == pytest.approx(total)


def test_a_perturbations_own_cells_are_excluded_from_its_deg_reference():
    """Both halves leave the vs-rest population, not just the half being tested."""
    from geneflow.evaluation.calibration import _pooled_statistics, _rest_statistics

    rng = np.random.default_rng(0)
    first = rng.normal(size=(30, 5))
    second = rng.normal(loc=4.0, size=(20, 5))
    total, squares, count = _pooled_statistics([first, second])
    rest_mean, rest_var, rest_n = _rest_statistics(total, squares, count, first)
    assert rest_n == 20
    np.testing.assert_allclose(rest_mean, second.mean(axis=0), atol=1e-10)
    np.testing.assert_allclose(rest_var, second.var(axis=0, ddof=1), atol=1e-8)


def test_the_mean_baseline_comes_from_training_perturbations_only():
    held_out, training, control, names, _ = synthetic_line(n_perturbations=6)
    context = build_context("SYNTH", held_out, training, control, names, seed=0)
    expected = np.stack(list(training.values())).mean(axis=0)
    np.testing.assert_allclose(context.mean_profile, expected)


def test_shallow_perturbations_are_dropped_and_counted_rather_than_scored():
    held_out, training, control, names, _ = synthetic_line(n_perturbations=8, n_cells=40)
    for gene in list(held_out)[:3]:
        held_out[gene] = held_out[gene][:5]
    context = build_context("SYNTH", held_out, training, control, names, seed=0)
    assert context.n_dropped == 3
    assert len(context.perturbations) == 5


def test_scoring_an_arm_on_a_subset_of_the_held_out_genes_is_refused():
    """Silently scoring fewer genes is how this project got a baseline measured on 89 easier ones."""
    context, _ = build(n_perturbations=6)
    predictions = {gene: context.mean_profile for gene in context.genes[:3]}
    with pytest.raises(KeyError, match="no prediction for"):
        context.score(predictions)


# -------------------------------------------------------------- the ordering of the controls


def test_the_positive_control_beats_the_negative_one_on_the_calibrated_metrics():
    """The minimum the framework must deliver: a predictor that has seen half the perturbation's
    own cells must outscore one that has seen nothing perturbation-specific."""
    context, _ = build(effect_size=3.0, noise=1.0, n_cells=60)
    controls = context.control_profiles()
    positive = aggregate(context.score(controls["interpolated_duplicate"]))
    negative = aggregate(context.score(controls["mean_baseline"]))
    assert positive["wmse"] < negative["wmse"]
    assert positive["nir"] > negative["nir"]
    assert positive["weighted_r2_deltactrl"] > negative["weighted_r2_deltactrl"]


def test_a_perfect_prediction_scores_at_the_perfect_value():
    context, _ = build(n_perturbations=8)
    scored = aggregate(context.score(context.truth_profiles()))
    assert scored["mse"] == pytest.approx(0.0, abs=1e-20)
    assert scored["wmse"] == pytest.approx(0.0, abs=1e-20)
    assert scored["nir"] == pytest.approx(1.0)
    assert scored["pearson_deltactrl"] == pytest.approx(1.0)
    assert scored["weighted_r2_deltactrl"] == pytest.approx(1.0)


# ------------------------------------------------------------------------- DRF, both regimes


def test_drf_is_high_for_every_metric_where_the_perturbation_signal_is_strong():
    """The paper's finding that MSE and Pearson are calibrated *where the signal is strong*."""
    context, _ = build(effect_size=4.0, noise=0.5, n_cells=80)
    drf = context.drf()
    for metric in ("wmse", "weighted_r2_deltactrl", "nir", "mse", "pearson_deltactrl"):
        assert drf[metric]["drf_mean"] > 0.3, (metric, drf[metric])


def test_weighting_rescues_calibration_where_the_signal_is_diluted():
    """Signal dilution, reproduced on demand: a handful of moved genes among many quiet ones.

    This is the paper's central empirical claim, as a test. With four affected genes out of 600
    and a large per-gene noise, unweighted MSE spends almost all of its mass on genes where the
    duplicate is only noise and the mean baseline is the better estimate — so its DRF collapses.
    WMSE puts the mass on the affected genes and keeps a usable dynamic range.
    """
    context, _ = build(
        n_genes=600, n_affected=4, effect_size=6.0, noise=2.0, n_cells=30, n_perturbations=30
    )
    raw = context.drf(positive="technical_duplicate")
    interpolated = context.drf()

    # Against the RAW duplicate, unweighted error is not merely blind but inverted: the positive
    # control scores WORSE than the uninformative one, because on 596 of 600 genes the duplicate
    # is noise and the mean baseline is an average over many more cells. This is the authors'
    # observation that the technical duplicate loses to the mean baseline on ~95% of
    # perturbations, reproduced on data where that is true by construction.
    assert raw["mse"]["drf_mean"] < 0
    assert raw["mae"]["drf_mean"] < 0
    assert raw["wmse"]["drf_mean"] > 0.5

    # Interpolating rescues the unweighted metrics, which is what the interpolated duplicate is
    # for — but weighting still resolves roughly twice the range, so the two are not substitutes.
    assert interpolated["mse"]["drf_mean"] > 0
    assert interpolated["wmse"]["drf_mean"] > 2 * interpolated["mse"]["drf_mean"]


def test_drf_collapses_towards_zero_when_there_is_no_perturbation_signal_to_find():
    """The other half of the interpretation: a DRF near zero where nothing is there to measure.

    Every perturbation moves nothing, so the duplicate half carries noise and no signal. No metric
    can separate the controls, and DRF must say so rather than reporting a comfortable number.
    """
    context, _ = build(effect_size=0.0, noise=1.0, n_cells=30, n_perturbations=30)
    drf = context.drf()
    for metric, row in drf.items():
        assert row["drf_mean"] < 0.25, (metric, row)


def test_drf_rises_with_cell_depth_at_a_fixed_effect_size():
    """Depth, which this project has measured as the limiting factor, must show up here too.

    Same perturbations and same effect size, more cells behind each half. The positive control
    gets closer to the truth, so every calibrated metric should resolve more of the range. If this
    failed, a low DRF on a shallow line could not be read as "the line is underpowered".
    """
    shallow, _ = build(n_cells=14, effect_size=1.0, noise=2.0, n_perturbations=30, seed=1)
    deep, _ = build(n_cells=300, effect_size=1.0, noise=2.0, n_perturbations=30, seed=1)
    assert deep.drf()["wmse"]["drf_mean"] > shallow.drf()["wmse"]["drf_mean"]
    assert deep.drf()["nir"]["drf_mean"] > shallow.drf()["nir"]["drf_mean"]


def test_drf_picks_a_negative_control_that_is_defined_for_each_metric():
    """A single negative control would make a third of the table nan; check the split is applied."""
    context, _ = build(n_perturbations=10)
    drf = context.drf()
    assert drf["pearson_deltactrl"]["negative_control"] == "mean_baseline"
    assert drf["pearson_deltapert"]["negative_control"] == "control_baseline"
    assert all(np.isfinite(row["drf_mean"]) for row in drf.values())


# ----------------------------------------------------- the artefact this project actually hit


def test_the_control_pool_moves_delta_pearson_and_leaves_wmse_and_nir_untouched():
    """Our own finding, stated as a property of the metrics rather than of one dataset.

    The mean-effect floor collapsed from 0.459 to 0.038 purely by estimating the control mean from
    more cells. Any metric with that sensitivity cannot support an absolute claim. Here the same
    held-out data is scored against a noisy control mean and a sharp one: delta Pearson must move
    and the profile-space metrics must not move at all.
    """
    held_out, training, control, names, _ = synthetic_line(n_perturbations=20, n_cells=60)
    rng = np.random.default_rng(99)

    sharp = build_context("SYNTH", held_out, training, control, names, seed=0)
    noisy_control = control[:8] + rng.normal(scale=3.0, size=(8, control.shape[1]))
    noisy = build_context("SYNTH", held_out, training, noisy_control, names, seed=0)

    arm = {gene: sharp.mean_profile for gene in sharp.genes}
    sharp_scores = aggregate(sharp.score(arm))
    noisy_scores = aggregate(noisy.score(arm))

    assert abs(sharp_scores["pearson_deltactrl"] - noisy_scores["pearson_deltactrl"]) > 0.1
    assert sharp_scores["wmse"] == pytest.approx(noisy_scores["wmse"])
    assert sharp_scores["nir"] == pytest.approx(noisy_scores["nir"])


# ------------------------------------------------------------------------------------------
# The distributional half
# ------------------------------------------------------------------------------------------


def bimodal_line(
    n_perturbations: int = 16,
    n_genes: int = 60,
    n_affected: int = 8,
    n_cells: int = 200,
    effect_size: float = 3.0,
    seed: int = 0,
):
    """A line whose perturbations give a TWO-MODE response, and correlated controls.

    Two departures from :func:`synthetic_line`, both deliberate and both load-bearing:

    * Only half the cells of a perturbation respond. That is the regime CRISPRi actually produces
      — a knockdown of 70-90% with cells differing in how strongly the gene was suppressed — and
      it is invisible to every mean-based metric, which sees one point shifted by half the effect.
    * The control cells carry three shared expression programmes rather than independent noise.
      With independent controls the off-diagonal covariance is noise, a prediction that copies
      control cells scores zero on raw covariance agreement, and a test built on such a fixture
      would pass while measuring nothing. Real control cells are strongly correlated, which is
      exactly why a control-copying arm scores well on the raw metric.
    """
    rng = np.random.default_rng(seed)
    base = rng.normal(loc=5.0, scale=1.0, size=n_genes)
    loadings = rng.normal(size=(3, n_genes))

    def cells(count: int) -> np.ndarray:
        programmes = rng.normal(size=(count, 3)) @ loadings
        return base + programmes + rng.normal(size=(count, n_genes))

    control = cells(400)
    held_out: dict[str, np.ndarray] = {}
    for i in range(n_perturbations):
        effect = np.zeros(n_genes)
        moved = rng.choice(n_genes, size=n_affected, replace=False)
        effect[moved] = rng.normal(scale=effect_size, size=n_affected)
        silenced = cells(n_cells // 2) + effect
        escapers = cells(n_cells - n_cells // 2)
        population = np.vstack([silenced, escapers])
        rng.shuffle(population)
        held_out[f"G{i:03d}"] = population

    training_profiles = {
        f"T{i:03d}": cells(n_cells).mean(axis=0) for i in range(n_perturbations)
    }
    return held_out, training_profiles, control, [f"g{i}" for i in range(n_genes)]


def test_a_context_without_cells_refuses_the_distributional_metrics_rather_than_guessing():
    held_out, training, control, names = bimodal_line(n_perturbations=4, n_cells=40)
    context = build_context("line", held_out, training, control, names, min_cells=8)
    with pytest.raises(ValueError, match="without cells"):
        context.distributional_drf()


def test_the_distributional_drf_resolves_a_two_mode_response_on_synthetic_cells():
    """End to end: build a context, measure the dynamic range of the spread metrics.

    This is the check that the wiring works and that the metrics can resolve something when there
    is something to resolve. It says nothing about our real lines — that is what the cluster runs
    are for, and the answer there may well be that they resolve nothing.
    """
    held_out, training, control, names = bimodal_line()
    context = build_context(
        "line", held_out, training, control, names, min_cells=8, keep_cells=True
    )
    drf = context.distributional_drf()

    assert drf["delta_cov_corr"]["drf_mean"] > 0.3
    assert drf["delta_cov_corr"]["perfect"] < 0.9, (
        "a delta metric's ceiling must be measured, not assumed to be 1"
    )
    # The positive control is the perturbation's own other half, so it must beat resampled
    # control cells on the metric that asks whether the covariance CHANGED.
    assert drf["delta_cov_corr"]["positive"] > drf["delta_cov_corr"]["negative"]


def test_the_negative_control_matches_the_mean_it_is_built_from():
    """The resampled control must be wrong about the distribution and right about the mean.

    If it were also wrong about the mean it would be a weak negative control, and a distributional
    metric beating it would not show anything a mean metric does not already show.
    """
    held_out, training, control, names = bimodal_line(n_perturbations=6)
    context = build_context(
        "line", held_out, training, control, names, min_cells=8, keep_cells=True
    )
    populations = context.distributional_populations()
    for gene in context.genes:
        truth = context.perturbations[gene].truth_cells
        assert truth is not None
        predicted = populations["resampled_control"][gene]
        # Tolerance is three standard errors of a 100-cell resample from this fixture's
        # correlated controls (per-gene sd ~2), not a fudge: the shift is applied exactly and
        # what remains is the sampling error of drawing the cells.
        assert predicted.mean(axis=0) == pytest.approx(truth.mean(axis=0), abs=1.0)


def test_keeping_cells_does_not_change_any_mean_metric():
    """The two halves of the scorer must not interfere: same seed, same numbers."""
    held_out, training, control, names = bimodal_line(n_perturbations=8)
    plain = build_context("line", held_out, training, control, names, min_cells=8)
    with_cells = build_context(
        "line", held_out, training, control, names, min_cells=8, keep_cells=True
    )
    assert plain.drf()["wmse"]["drf_mean"] == pytest.approx(
        with_cells.drf()["wmse"]["drf_mean"]
    )
