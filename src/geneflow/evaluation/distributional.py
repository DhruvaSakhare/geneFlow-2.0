"""Metrics on the SPREAD of a predicted cell population, not only on its mean.

Why this module exists. Every metric this project has reported — delta Pearson, the calibrated
metrics of :mod:`geneflow.evaluation.calibrated`, and every column of cell-eval2's ``vcc2026``
profile — is computed on the per-perturbation MEAN profile. That is exactly the statistic a
constant predicts well, so a generative model has structurally nowhere to win: predicting the
right mean with the wrong distribution is unpunished, and predicting the right distribution buys
nothing. A flow arm scored on mean metrics alone is guaranteed to look pointless whatever it
learns, which makes "is flow better than the average?" unanswerable rather than answered.

What is measured here, and why each one:

* **Per-gene variance agreement.** The cheapest thing a population model can get right that a
  mean cannot express at all. Reported as the correlation of log variances across genes, and
  separately as a calibration number (the median log ratio), because a model can rank genes'
  variability correctly while being uniformly over- or under-dispersed, and those are different
  faults with different fixes.
* **Gene-gene covariance structure.** Whether genes move together in the prediction as they do in
  the data. Three views, following cell-eval2's ``cell`` profile, which the competition does not
  score and which is therefore ours to add: correlation of the off-diagonal entries (pattern),
  Lin's concordance on the same entries (pattern *and* scale), and the participation ratio of the
  eigenvalue spectrum (effective dimensionality — whether the response is one shared direction or
  many).
* **Bimodality.** CRISPRi knocks a gene down by 70-90%, and cells within one perturbation differ
  in how strongly it was actually suppressed, so the true single-cell response is often two modes
  — escapers and knocked-down cells — which a mean smears into one shifted point. Sarle's
  bimodality coefficient is used rather than Hartigan's dip: it is a closed form in the sample
  skewness and kurtosis, needs no bootstrap, and has an exactly known value on a uniform sample
  (5/9), which makes it testable against a known answer rather than against itself.

THE TRAP THIS MODULE IS BUILT AROUND, stated plainly because it is the same trap delta Pearson
fell into. Our baselines predict a perturbation by resampling real control cells and adding a
mean shift. Such a prediction has, by construction, EXACTLY the control population's variance and
covariance. So a raw covariance-agreement score will look excellent for a predictor that knows
nothing about the perturbation, for the same reason delta Pearson looked excellent for a constant
— the shared, perturbation-independent structure dominates. Every metric here therefore has a
``delta`` form, referenced to the control population's own statistic, and the delta form is the
one to report. The raw form is kept so the size of that shared component is visible rather than
assumed, and so the two can be compared under a dynamic range fraction.

Nothing here is validated yet. Whether these metrics resolve anything on our lines is an
empirical question, answered by measuring their dynamic range with
:func:`geneflow.evaluation.calibrated.dynamic_range_fraction` against the same positive and
negative controls the mean metrics use. If they turn out to be uncalibrated on our data, that is
as useful a result as their working, and it must be reported rather than buried.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = [
    "DISTRIBUTIONAL_DIRECTION",
    "DELTA_REFERENCED",
    "aggregate",
    "resampled_control",
    "split_halves",
    "bimodality_coefficient",
    "concordance",
    "control_variances",
    "covariance_agreement",
    "effective_dimension",
    "gene_subset",
    "CELLS_PER_GENE",
    "MAX_COVARIANCE_GENES",
    "log_variance_agreement",
    "perfect_reference",
    "score_population",
    "variance_calibration",
]


#: metric -> (higher is better, the value a perfect prediction takes, or ``None`` where that value
#: has to be MEASURED per perturbation rather than read from a table). Mirrors
#: :data:`geneflow.evaluation.calibrated.METRIC_DIRECTION` so that both tables can be fed to the
#: same dynamic-range machinery without either being silently inverted.
#:
#: WHY SOME PERFECT VALUES ARE None, which cost a wrong number before it was caught. A delta
#: metric's perfect value is NOT 1. A flawless predictor reproduces the observed cells exactly, so
#: its raw ``cov_corr`` is 1 and its DELTA is ``1 - (what the control population already scores)``
#: — which is a property of the data, around 0.14 on a realistic synthetic world and unknown on
#: ours. Putting 1.0 in this table made every delta metric's dynamic range read about 0.14 when
#: the true figure was 0.97: the metrics looked nearly blind when they were nearly perfect. Use
#: :func:`perfect_reference` to measure it; a ``None`` here is a refusal to guess, not a gap.
DISTRIBUTIONAL_DIRECTION: dict[str, tuple[bool, float | None]] = {
    "var_log_pearson": (True, 1.0),
    "var_log_ratio_abs": (False, 0.0),
    "cov_corr": (True, 1.0),
    "cov_ccc": (True, 1.0),
    "cov_eig_ratio": (True, 1.0),
    "delta_var_log_pearson": (True, None),
    "delta_cov_corr": (True, None),
    "delta_cov_ccc": (True, None),
    "bimodality_pearson": (True, 1.0),
    "bimodality_mae": (False, 0.0),
}

#: The metrics that are referenced to the control population's own statistic. These are the ones
#: to report: their raw counterparts are dominated by structure every predictor shares with the
#: controls, including predictors that know nothing about the perturbation.
DELTA_REFERENCED = frozenset(
    {"delta_var_log_pearson", "delta_cov_corr", "delta_cov_ccc"}
)


#: Cells needed per gene before a covariance off-diagonal is worth estimating. Not a convention —
#: measured. On synthetic two-mode data the dynamic range of ``delta_cov_corr`` runs:
#:
#: ===========  ========  ========  ========  ========
#: cells/half   10 genes  20 genes  40 genes  60 genes
#: ===========  ========  ========  ========  ========
#: 100             0.759     0.566     0.229     0.060
#: 200             0.863     0.607     0.360     0.199
#: 400             0.908     0.828     0.589     0.468
#: ===========  ========  ========  ========  ========
#:
#: So the metric is not blind or sighted in itself: it is blind at the wrong ratio. Ten cells per
#: gene keeps it above about 0.75 at every depth tested, and that is where this is set. Scoring
#: 60 genes from 100 cells reports 0.06 and would have been read as "covariance structure is
#: unmeasurable on our data" when it was only a mis-specified subset.
CELLS_PER_GENE = 10

#: Never score more genes than this, however many cells there are. Beyond a few dozen the
#: off-diagonal is dominated by weakly-moved genes and the number stops being about the response.
MAX_COVARIANCE_GENES = 40


def gene_subset(
    weights: np.ndarray | None,
    n_genes: int,
    top_n: int | None = None,
    n_cells: int | None = None,
) -> np.ndarray:
    """Which genes the covariance metrics are computed on.

    A covariance matrix over the full 4,000-gene panel is 16 million entries per perturbation, and
    with a few hundred cells behind it almost all of those entries are noise: a sample covariance
    needs more cells than genes before its off-diagonal is estimated at all, and we have 25 to 400
    cells against 4,000 genes. Restricting to the genes that actually moved is therefore not an
    optimisation but a condition for the estimate to mean anything.

    With ``top_n`` unset and ``n_cells`` given, the count is chosen as ``n_cells //
    CELLS_PER_GENE``, capped at :data:`MAX_COVARIANCE_GENES` and floored at 5. That is the setting
    to use: a fixed count silently reports a well-behaved metric as blind whenever the depth does
    not support it, which is the same error as reading a delta metric's ceiling off a table.

    With DEG weights, takes the heaviest genes. Without them, takes the first ones, which is only
    sensible for a caller that has already narrowed the axis — a run with no DEGs has no
    principled subset, and the honest answer there is that these metrics do not apply.
    """
    if top_n is None:
        if n_cells is None:
            raise ValueError("give either top_n or n_cells, so the subset has a justification")
        top_n = int(np.clip(n_cells // CELLS_PER_GENE, 5, MAX_COVARIANCE_GENES))
    if weights is None:
        return np.arange(min(top_n, n_genes))
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape[0] != n_genes:
        raise ValueError(f"weights cover {weights.shape[0]} genes, the data has {n_genes}")
    take = min(top_n, n_genes)
    return np.argsort(weights)[::-1][:take]


def _variances(population: np.ndarray) -> np.ndarray:
    """Per-gene sample variance, unbiased.

    ``ddof=1`` matters here and is not a detail: the predicted and observed populations routinely
    have different cell counts (100 predicted against 25 observed is a real case in this project),
    and the biased estimator's shrinkage depends on n, so comparing a biased variance from 25 cells
    with one from 100 would report a difference in cell count as a difference in dispersion.
    """
    population = np.asarray(population, dtype=np.float64)
    if population.shape[0] < 2:
        return np.full(population.shape[1], np.nan)
    return population.var(axis=0, ddof=1)


def log_variance_agreement(
    predicted: np.ndarray,
    observed: np.ndarray,
    floor: float = 1e-8,
    predicted_variances: np.ndarray | None = None,
) -> float:
    """Pearson correlation of log per-gene variances, across genes.

    Logs rather than raw variances because gene variance spans orders of magnitude and a raw
    correlation would be decided entirely by the few loudest genes. ``floor`` guards genes with no
    variance in either population; genes floored in both are dropped rather than counted as
    agreeing, since two zeros agree trivially.
    """
    pred_var = _variances(predicted) if predicted_variances is None else predicted_variances
    obs_var = _variances(observed)
    usable = np.isfinite(pred_var) & np.isfinite(obs_var)
    usable &= (pred_var > floor) | (obs_var > floor)
    if usable.sum() < 3:
        return float("nan")
    left = np.log(np.maximum(pred_var[usable], floor))
    right = np.log(np.maximum(obs_var[usable], floor))
    if left.std() == 0 or right.std() == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def variance_calibration(
    predicted: np.ndarray, observed: np.ndarray, floor: float = 1e-8
) -> float:
    """Median absolute log ratio of predicted to observed per-gene variance.

    Zero means the spread is right on the typical gene. This is deliberately separate from
    :func:`log_variance_agreement`, which a uniformly over-dispersed model can still score 1.0 on:
    ranking genes' variability correctly and getting the amount of variability right are different
    abilities, and a model that fails only the second needs a different fix (a temperature or a
    likelihood term) from one that fails the first.

    Returned as an absolute value so it is a loss with a perfect value of 0, which the dynamic
    range machinery can read. The signed median is the more informative number for a human and is
    worth printing beside it when debugging a model.
    """
    pred_var = _variances(predicted)
    obs_var = _variances(observed)
    usable = np.isfinite(pred_var) & np.isfinite(obs_var)
    usable &= (pred_var > floor) & (obs_var > floor)
    if not usable.any():
        return float("nan")
    ratio = np.log(pred_var[usable]) - np.log(obs_var[usable])
    return float(np.median(np.abs(ratio)))


def _offdiagonal(matrix: np.ndarray) -> np.ndarray:
    """The upper triangle of a square matrix, excluding the diagonal.

    The diagonal is per-gene variance, which has its own metrics above. Leaving it in would let a
    model score well on "covariance structure" purely by getting variances right, which is the
    easier and already-measured half.
    """
    rows, cols = np.triu_indices(matrix.shape[0], k=1)
    return matrix[rows, cols]


def concordance(left: np.ndarray, right: np.ndarray) -> float:
    """Lin's concordance correlation coefficient.

    ``2 * cov / (var_l + var_r + (mean_l - mean_r)**2)``. Unlike a Pearson correlation this
    penalises a systematic scale or offset difference, so a prediction whose covariance has the
    right pattern at half the magnitude scores well on ``cov_corr`` and poorly here. Both are
    reported because the difference between them localises the fault.
    """
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.size < 2 or left.shape != right.shape:
        return float("nan")
    var_l = left.var()
    var_r = right.var()
    if var_l == 0 and var_r == 0:
        return float("nan")
    covariance = ((left - left.mean()) * (right - right.mean())).mean()
    denominator = var_l + var_r + (left.mean() - right.mean()) ** 2
    if denominator == 0:
        return float("nan")
    return float(2.0 * covariance / denominator)


def covariance_agreement(
    predicted: np.ndarray, observed: np.ndarray, genes: np.ndarray | None = None
) -> tuple[float, float]:
    """``(pearson, concordance)`` between the two populations' off-diagonal covariances."""
    predicted = np.asarray(predicted, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    if genes is not None:
        predicted = predicted[:, genes]
        observed = observed[:, genes]
    if predicted.shape[0] < 3 or observed.shape[0] < 3 or predicted.shape[1] < 2:
        return float("nan"), float("nan")
    left = _offdiagonal(np.cov(predicted, rowvar=False))
    right = _offdiagonal(np.cov(observed, rowvar=False))
    if left.std() == 0 or right.std() == 0:
        return float("nan"), float("nan")
    return float(np.corrcoef(left, right)[0, 1]), concordance(left, right)


def effective_dimension(population: np.ndarray, genes: np.ndarray | None = None) -> float:
    """Participation ratio of the covariance spectrum: ``(sum l)^2 / sum l^2``.

    An interpretable count rather than an abstract number — it is 1 when all the variance lies in
    one direction and k when it is spread evenly over k. This is how a smeared prediction gives
    itself away: collapsing a two-mode response onto one shifted point concentrates the variance
    in fewer directions than the data has, and no mean-based metric notices.

    Negative eigenvalues (a sample covariance from fewer cells than genes is singular, and
    round-off puts some eigenvalues slightly below zero) are clipped to zero rather than dropped,
    so the count is not inflated by discarding them.
    """
    population = np.asarray(population, dtype=np.float64)
    if genes is not None:
        population = population[:, genes]
    if population.shape[0] < 3:
        return float("nan")
    eigenvalues = np.clip(np.linalg.eigvalsh(np.cov(population, rowvar=False)), 0.0, None)
    total = eigenvalues.sum()
    if total <= 0:
        return float("nan")
    return float(total**2 / np.square(eigenvalues).sum())


def bimodality_coefficient(values: np.ndarray) -> float:
    """Sarle's bimodality coefficient, ``(skew^2 + 1) / (kurtosis + 3(n-1)^2/((n-2)(n-3)))``.

    Sample skewness and excess kurtosis, both with the usual small-sample corrections, so the
    value is comparable between populations of different sizes — which they always are here.

    How to read it: 5/9 (0.5556) exactly for a uniform sample, below that for a unimodal one, and
    above for a distribution with two modes or heavy shoulders. It is a heuristic, not a test: a
    strongly skewed unimodal distribution also scores above 5/9, which is why the metrics built on
    it compare the prediction's coefficient with the DATA's rather than thresholding either.

    Needs at least four values, since the correction divides by ``(n - 2)(n - 3)``.
    """
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    if n < 4:
        return float("nan")
    deviation = values - values.mean()
    variance = (deviation**2).mean()
    if variance <= 0:
        return float("nan")
    m3 = (deviation**3).mean()
    m4 = (deviation**4).mean()
    skew = m3 / variance**1.5
    excess = m4 / variance**2 - 3.0
    # Sample corrections, as in scipy's bias=False.
    skew *= np.sqrt(n * (n - 1)) / (n - 2)
    excess = ((n + 1) * excess + 6) * (n - 1) / ((n - 2) * (n - 3))
    correction = 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    return float((skew**2 + 1.0) / (excess + correction))


def _bimodality_profile(population: np.ndarray, genes: np.ndarray) -> np.ndarray:
    return np.array([bimodality_coefficient(population[:, gene]) for gene in genes])


def control_variances(control: np.ndarray) -> np.ndarray:
    """The control population's per-gene variance, to be computed ONCE and passed in.

    Not an optimisation in the usual sense — it is what makes an uncapped control pool usable.
    Every delta metric references the control population, so :func:`score_population` scans it
    once per call, and it is called twice per perturbation plus once more per delta metric for
    :func:`perfect_reference`: about five hundred times on a hundred held-out genes. With the
    20,000-cell cap that was a few seconds; with KOLF2.1J's full 146,747 controls over a
    4,000-gene panel it is a 4.7 GB float64 scan each time, and numpy's ``var`` allocates a
    temporary of the same size, so the measurement spends most of its time recomputing one
    constant. Caching it changes no number: there is a test asserting the two paths agree.
    """
    return _variances(control)


def score_population(
    predicted: np.ndarray,
    observed: np.ndarray,
    control: np.ndarray,
    weights: np.ndarray | None = None,
    top_n: int | None = None,
    control_variances: np.ndarray | None = None,
) -> dict[str, float]:
    """Every distributional metric for one perturbation.

    ``control`` is the control population, used to form the delta metrics: each raw agreement is
    reported beside the agreement the CONTROL population itself achieves against the observed
    cells, and the delta is the improvement over that. A prediction built by resampling control
    cells and adding a mean shift scores zero on every delta metric by construction, which is the
    point — that predictor knows nothing about this perturbation's distribution, and the raw
    metrics cannot tell.

    ``weights`` are the DEG weights from :mod:`geneflow.evaluation.calibrated`, used only to pick
    which ``top_n`` genes the covariance and bimodality metrics look at. They are not used to
    weight the metrics themselves: a covariance entry is already a statement about two genes, and
    weighting it by either gene's t-statistic would make the number hard to interpret and
    impossible to compare with cell-eval2's.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    control = np.asarray(control, dtype=np.float64)
    if predicted.shape[1] != observed.shape[1] or predicted.shape[1] != control.shape[1]:
        raise ValueError(
            f"gene axes disagree: predicted {predicted.shape[1]}, observed "
            f"{observed.shape[1]}, control {control.shape[1]}"
        )

    # The subset follows the OBSERVED cell count, not the predicted one: the ceiling on what can
    # be estimated is set by the data, and a model that emits ten thousand cells does not thereby
    # earn a wider covariance.
    genes = gene_subset(
        weights, predicted.shape[1], top_n=top_n, n_cells=observed.shape[0]
    )

    var_pearson = log_variance_agreement(predicted, observed)
    control_var_pearson = log_variance_agreement(
        control, observed, predicted_variances=control_variances
    )
    cov_corr, cov_ccc = covariance_agreement(predicted, observed, genes)
    control_cov_corr, control_cov_ccc = covariance_agreement(control, observed, genes)

    predicted_dimension = effective_dimension(predicted, genes)
    observed_dimension = effective_dimension(observed, genes)
    if np.isfinite(predicted_dimension) and np.isfinite(observed_dimension):
        # A ratio in [0, 1] either way round, so over- and under-dispersion in the number of
        # directions are penalised alike and 1 means agreement rather than "larger is better".
        eig_ratio = float(
            min(predicted_dimension, observed_dimension)
            / max(predicted_dimension, observed_dimension)
        )
    else:
        eig_ratio = float("nan")

    predicted_bimodality = _bimodality_profile(predicted, genes)
    observed_bimodality = _bimodality_profile(observed, genes)
    usable = np.isfinite(predicted_bimodality) & np.isfinite(observed_bimodality)
    if usable.sum() >= 3 and predicted_bimodality[usable].std() > 0:
        bimodality_pearson = float(
            np.corrcoef(predicted_bimodality[usable], observed_bimodality[usable])[0, 1]
        )
    else:
        bimodality_pearson = float("nan")
    bimodality_mae = (
        float(np.mean(np.abs(predicted_bimodality[usable] - observed_bimodality[usable])))
        if usable.any()
        else float("nan")
    )

    return {
        "var_log_pearson": var_pearson,
        "var_log_ratio_abs": variance_calibration(predicted, observed),
        "cov_corr": cov_corr,
        "cov_ccc": cov_ccc,
        "cov_eig_ratio": eig_ratio,
        "delta_var_log_pearson": var_pearson - control_var_pearson,
        "delta_cov_corr": cov_corr - control_cov_corr,
        "delta_cov_ccc": cov_ccc - control_cov_ccc,
        "bimodality_pearson": bimodality_pearson,
        "bimodality_mae": bimodality_mae,
        "n_genes_scored": float(genes.size),
    }


def perfect_reference(
    observed: np.ndarray,
    control: np.ndarray,
    weights: np.ndarray | None = None,
    top_n: int | None = None,
    control_variances: np.ndarray | None = None,
) -> dict[str, float]:
    """What a flawless predictor scores on each metric, for THIS perturbation.

    Obtained by scoring the observed cells against themselves: a prediction that reproduces the
    data exactly is the definition of perfect, and for the raw metrics it recovers the tabled
    values (1 for the agreements, 0 for the losses). For the DELTA metrics it is the only way to
    get the number at all, because their ceiling is ``1 - (what the control population scores)``,
    which depends on how much structure this perturbation shares with the controls.

    Pass the result to :func:`geneflow.evaluation.calibrated.dynamic_range_fraction` as
    ``perfect`` wherever :data:`DISTRIBUTIONAL_DIRECTION` gives ``None``.

    Note the asymmetry this does NOT remove: the positive control is scored from half the cells on
    each side, while this reference has all of them on both. So the ceiling it reports is the one
    a predictor with infinite cells would reach, and a positive control short of it is partly
    short because of cell count. That is the same caveat the mean metrics carry and is why the
    depth ladder matters for these too.
    """
    return score_population(
        observed,
        observed,
        control,
        weights=weights,
        top_n=top_n,
        control_variances=control_variances,
    )


def split_halves(n_cells: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Split a population in two, for the positive control.

    The same construction as the technical duplicate of the mean metrics: one half of a
    perturbation's real cells is the ground truth and the other predicts it. On distributional
    metrics this is the right positive control and a demanding one — it has the correct
    distribution by construction, and whatever it scores is the ceiling imposed by having half the
    cells on each side.
    """
    if n_cells < 8:
        raise ValueError(
            f"{n_cells} cells cannot carry a distributional split-half; covariance from four "
            "cells is not an estimate"
        )
    order = rng.permutation(n_cells)
    middle = n_cells // 2
    return order[:middle], order[middle:]


def resampled_control(
    control: np.ndarray, n_cells: int, shift: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """The negative control: real control cells, resampled, plus a mean shift.

    This is exactly what our closed-form arms produce, and exactly what the Rasmussen lab's
    cell-builder step produces — so it is not a strawman but the thing to beat. It has the right
    mean (whatever ``shift`` encodes) and the control population's distribution, so a metric that
    cannot separate it from a real technical duplicate is a metric a generative model cannot win
    on, however good it is.
    """
    if control.shape[0] == 0:
        raise ValueError("no control cells to resample")
    picked = rng.integers(0, control.shape[0], size=n_cells)
    return np.asarray(control, dtype=np.float64)[picked] + np.asarray(shift, dtype=np.float64)


def aggregate(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    """Mean over perturbations, ignoring nan, with a count of how many contributed each metric."""
    if not rows:
        return {}
    summary: dict[str, float] = {}
    for metric in rows[0]:
        values = np.array([row.get(metric, np.nan) for row in rows], dtype=np.float64)
        finite = values[np.isfinite(values)]
        summary[metric] = float(finite.mean()) if finite.size else float("nan")
        summary[f"n_{metric}"] = float(finite.size)
    return summary
