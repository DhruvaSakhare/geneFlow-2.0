"""Well-calibrated perturbation metrics, after Miller et al. 2025.

Every number this project has reported rests on control-referenced delta Pearson, and that
metric has been failing us in a way we diagnosed from the inside: the mean-effect floor
collapsed from 0.459 to 0.038 purely by sharpening the control pool, and in three of four cell
lines the split-half ceiling sits *below* the line's own floor. Miller et al., "Deep
Learning-Based Genetic Perturbation Models Do Outperform Uninformative Baselines on
Well-Calibrated Metrics" (bioRxiv 2025.10.20.683304), name the same artefact from the outside and
give it a diagnosis and a cure.

Their argument in two sentences. *Control bias* — systematic differences between control and
perturbed cells — inflates every control-referenced correlation by a component that is shared
across perturbations, which a constant predicts perfectly. *Signal dilution* — most genes are
unaffected by most perturbations — lets an unweighted error metric be dominated by genes that
carry no perturbation signal at all. Together these let an uninformative predictor score well,
which is not a statement about the models.

The cure is a calibration measurement rather than a better metric chosen by taste. A metric is
given a **negative control** (the mean baseline, which by construction knows nothing
perturbation-specific) and a **positive control** (a predictor built from held-out measurements of
the same perturbation, which by construction knows a great deal), and the **dynamic range
fraction** asks what portion of the gap between the negative control and a perfect prediction the
metric actually resolves. A metric with a DRF near zero cannot tell the two apart, so a model
scoring near the negative control under it means nothing either way.

What is implemented here, and where each definition comes from:

* :func:`wmse` and :func:`weighted_r2` — the DEG-weighted error and coefficient of determination
  (Mejia et al., their ref. 9), with weights from :func:`deg_weights`.
* :func:`normalized_inverse_rank` — NIR (Wu et al., their ref. 10, the "transposed-rank" metric).
* :func:`technical_duplicate_split` and :func:`interpolated_duplicate` — the positive controls.
* :func:`dynamic_range_fraction` — the meta-metric, eq. 7 of the paper.

Definitions were taken from the authors' own implementation
(github.com/shiftbioscience/Perturbation-Models-Outperform-Baselines, ``cellsimbench``) rather
than reconstructed from the text, because several choices that change the numbers are not in the
paper: DRF is clipped to [-1, 1]; the negative control is the *control* baseline rather than the
mean baseline for metrics referenced to the perturbed mean, since the mean baseline would give a
zero-variance delta there; DEG weights are squared after min-max normalisation; and DEGs are
computed against the *other perturbed cells*, never against the controls. Where this module
departs from theirs the docstring says so and why.

**One thing to keep in sight when reading any DRF from this module.** The positive control is
built from half of each perturbation's cells, so it carries the measurement noise of half our
depth. Our own depth ladder says that below roughly a thousand cells per perturbation the
measurement does not resolve much, so a low DRF on a shallow line is evidence that the *benchmark*
is underpowered, not only that the metric is blind. The two are separable only by comparing DRF
across lines of different depth, which is what :mod:`scripts.run_calibration` is for.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

#: ``metric -> (higher_is_better, value_of_a_perfect_prediction)``.
#:
#: DRF needs both: the direction decides which way the gap is measured, and the perfect value is
#: the far end of the ideal range. These are the authors' own settings. Note that this project's
#: other metric tables are all oriented higher-is-better by convention
#: (:mod:`geneflow.evaluation.metrics`), whereas the names here keep the paper's orientation so
#: that a number can sit beside a published one without one of them being silently inverted.
METRIC_DIRECTION: dict[str, tuple[bool, float]] = {
    "mse": (False, 0.0),
    "mse_degs": (False, 0.0),
    "wmse": (False, 0.0),
    "mae": (False, 0.0),
    "wmae": (False, 0.0),
    "pearson_deltactrl": (True, 1.0),
    "pearson_deltactrl_degs": (True, 1.0),
    "pearson_deltapert": (True, 1.0),
    "r2_deltactrl": (True, 1.0),
    "r2_deltapert": (True, 1.0),
    "weighted_r2_deltactrl": (True, 1.0),
    "weighted_r2_deltapert": (True, 1.0),
    "nir": (True, 1.0),
}

#: Metrics referenced to the *perturbed* mean, for which the mean baseline is a degenerate
#: negative control: its delta from the perturbed mean is identically zero, so the correlation is
#: undefined rather than bad. The control baseline is the negative control for these.
PERTURBED_REFERENCED = frozenset(
    {"pearson_deltapert", "r2_deltapert", "weighted_r2_deltapert"}
)

#: Metrics referenced to the *control* mean, for which the control baseline is the degenerate one
#: for the mirror-image reason. The mean baseline is the negative control for these.
CONTROL_REFERENCED = frozenset(
    {
        "pearson_deltactrl",
        "pearson_deltactrl_degs",
        "r2_deltactrl",
        "weighted_r2_deltactrl",
    }
)


# --------------------------------------------------------------------------------------------
# Differential expression, and the weights it produces
# --------------------------------------------------------------------------------------------


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values, enforced monotone.

    Applied *per perturbation*, over genes, which is the question being asked of each one: how
    many genes did this perturbation move. Correcting across perturbations as well would be
    answering a different question and would make the weights depend on how many perturbations
    happen to be in the run.
    """
    pvalues = np.asarray(pvalues, dtype=np.float64)
    if pvalues.ndim != 1:
        raise ValueError("p-values must be 1-D")
    n = pvalues.shape[0]
    if n == 0:
        return pvalues.copy()
    order = np.argsort(pvalues, kind="stable")
    ranked = pvalues[order] * n / np.arange(1, n + 1)
    # Monotone from the top down, so a gene is never given a smaller adjusted p-value than a gene
    # that was less significant than it.
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty(n, dtype=np.float64)
    adjusted[order] = np.clip(ranked, 0.0, 1.0)
    return adjusted


def welch_degs(
    group: np.ndarray,
    rest_mean: np.ndarray,
    rest_var: np.ndarray,
    rest_n: int,
    overestimate_variance: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Welch's t per gene for one perturbation against the other perturbed cells.

    The reference is the **other perturbed cells**, not the controls. That is the paper's choice
    and it is load-bearing rather than incidental: weighting by DEGs-against-control would weight
    every perturbation towards the genes that respond to being perturbed at all, which is the
    shared component the whole exercise is trying to stop rewarding. Against the other perturbed
    cells, the weights fall on the genes that make this perturbation *different from the others*.

    Args:
        group: This perturbation's cells, ``(n_cells, n_genes)``.
        rest_mean: Mean over all other perturbed cells, ``(n_genes,)``.
        rest_var: Variance over all other perturbed cells, ``(n_genes,)``.
        rest_n: How many cells are behind ``rest_mean``. Used only for the degrees of freedom when
            ``overestimate_variance`` is False.
        overestimate_variance: Scanpy's ``t-test_overestim_var``, which the authors' pipeline uses
            via ``rank_genes_groups``: the reference group's variance term is divided by the
            *group's* cell count rather than its own. With tens of thousands of reference cells the
            reference's standard error would otherwise vanish and every gene would come out
            significant; this deliberately keeps the test conservative.

    Returns:
        ``(scores, adjusted_pvalues)``, each ``(n_genes,)``. ``scores`` are signed t statistics —
        the sign is the direction of the shift and is used by nothing here, since the weights take
        an absolute value, but it is returned because a caller checking a DEG direction needs it.
    """
    group = np.asarray(group, dtype=np.float64)
    if group.ndim != 2:
        raise ValueError("group must be 2-D (n_cells, n_genes)")
    n_group = group.shape[0]
    if n_group < 2:
        raise ValueError(f"a t-test needs at least two cells, got {n_group}")
    rest_mean = np.asarray(rest_mean, dtype=np.float64)
    rest_var = np.asarray(rest_var, dtype=np.float64)
    if rest_mean.shape != (group.shape[1],) or rest_var.shape != rest_mean.shape:
        raise ValueError(
            f"reference statistics are {rest_mean.shape}/{rest_var.shape}, expected "
            f"({group.shape[1]},) for both"
        )

    group_mean = group.mean(axis=0)
    group_var = group.var(axis=0, ddof=1)
    n_rest = n_group if overestimate_variance else max(int(rest_n), 2)

    term_group = group_var / n_group
    term_rest = rest_var / n_rest
    denominator = np.sqrt(term_group + term_rest)
    scores = np.zeros_like(group_mean)
    moving = denominator > 0
    scores[moving] = (group_mean[moving] - rest_mean[moving]) / denominator[moving]

    # Welch-Satterthwaite. A gene with no variance on either side has no test; it is given a
    # p-value of 1 rather than nan, so that it earns a weight of zero instead of poisoning the
    # min-max normalisation with a nan.
    with np.errstate(divide="ignore", invalid="ignore"):
        dof = (term_group + term_rest) ** 2 / (
            term_group**2 / max(n_group - 1, 1) + term_rest**2 / max(n_rest - 1, 1)
        )
    dof = np.where(np.isfinite(dof) & (dof > 0), dof, 1.0)

    from scipy import stats

    pvalues = np.ones_like(scores)
    pvalues[moving] = 2.0 * stats.t.sf(np.abs(scores[moving]), dof[moving])
    return scores, benjamini_hochberg(pvalues)


def deg_weights(scores: np.ndarray) -> np.ndarray:
    """Per-gene evaluation weights from DEG test statistics.

    Absolute statistic, min-max normalised to [0, 1], then **squared**. The squaring is the
    authors' and it is the point of the whole weighting: it pushes weight sharply onto the few
    genes a perturbation actually moved, which is the direct answer to signal dilution. A linear
    weighting still spends most of its mass on the thousands of genes that did nothing, because
    there are so many of them.

    Returns zeros where every statistic is identical, which gives a degenerate weighting that
    :func:`wmse` refuses rather than silently treating as uniform.
    """
    scores = np.asarray(scores, dtype=np.float64)
    absolute = np.abs(scores)
    absolute = np.nan_to_num(absolute, nan=0.0, posinf=0.0, neginf=0.0)
    low, high = absolute.min(), absolute.max()
    if high <= low:
        return np.zeros_like(absolute)
    return ((absolute - low) / (high - low)) ** 2


def deg_mask(adjusted_pvalues: np.ndarray, top_n: int = 100) -> np.ndarray:
    """The ``top_n`` most significant genes as a boolean mask.

    A fixed count rather than a p-value threshold, matching the authors' ``topn=100``: the number
    of genes clearing 0.05 varies by orders of magnitude between perturbations, so a threshold
    would make ``mse_degs`` an average over gene sets of wildly different sizes.
    """
    adjusted_pvalues = np.asarray(adjusted_pvalues, dtype=np.float64)
    mask = np.zeros(adjusted_pvalues.shape[0], dtype=bool)
    k = min(int(top_n), adjusted_pvalues.shape[0])
    if k > 0:
        mask[np.argsort(adjusted_pvalues, kind="stable")[:k]] = True
    return mask


# --------------------------------------------------------------------------------------------
# The metrics themselves
# --------------------------------------------------------------------------------------------


def wmse(predicted: np.ndarray, observed: np.ndarray, weights: np.ndarray) -> float:
    """DEG-weighted mean squared error between two expression profiles.

    Weights are normalised to sum to one, so WMSE is on the same scale as MSE and the two can sit
    in one table. Note that this is computed on **profiles**, not on deltas: unlike every
    correlation in this project it never touches the control pool, which is exactly why it is
    immune to the control-bias artefact that collapsed our floor.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if predicted.shape != observed.shape or predicted.shape != weights.shape:
        raise ValueError(
            f"shapes disagree: predicted {predicted.shape}, observed {observed.shape}, "
            f"weights {weights.shape}"
        )
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError(
            "weights sum to zero, so every gene would be ignored. This happens when a "
            "perturbation's DEG statistics are all identical — usually too few cells to test. "
            "Drop the perturbation rather than weighting it uniformly, which would silently turn "
            "WMSE back into MSE."
        )
    return float(np.sum((weights / total) * (predicted - observed) ** 2))


def wmae(predicted: np.ndarray, observed: np.ndarray, weights: np.ndarray) -> float:
    """:func:`wmse` with an absolute rather than a squared error."""
    predicted = np.asarray(predicted, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if predicted.shape != observed.shape or predicted.shape != weights.shape:
        raise ValueError("shapes disagree between predicted, observed and weights")
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("weights sum to zero; see wmse for why this is refused")
    return float(np.sum((weights / total) * np.abs(predicted - observed)))


def weighted_r2(
    observed: np.ndarray,
    predicted: np.ndarray,
    weights: np.ndarray | None = None,
    floor: float = -1.0,
) -> float:
    """Coefficient of determination on delta vectors, optionally DEG-weighted.

    ``1 - SS_res / SS_tot`` with both sums weighted, where ``SS_tot`` is taken about the
    *weighted* mean of the observed deltas. Unlike a correlation this does not forgive a wrong
    scale: a prediction with the right shape and half the magnitude is penalised, which is the
    property that makes it harder to satisfy with a constant.

    Clipped below at ``floor`` (-1, the authors' value). Without a floor a single badly-scaled
    prediction can produce an R² of -400 and dominate any average taken over perturbations. The
    clip is a reporting decision and it does lose information: a value of exactly -1 means "at
    least this bad", not "this bad".

    Returns ``nan`` where the observed deltas have no weighted variance, since there is then
    nothing for a prediction to explain.
    """
    observed = np.asarray(observed, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if observed.shape != predicted.shape:
        raise ValueError(f"shapes disagree: {observed.shape} vs {predicted.shape}")
    if observed.shape[0] < 2:
        return float("nan")

    if weights is None:
        w = np.ones_like(observed)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != observed.shape:
            raise ValueError(f"weights are {w.shape}, expected {observed.shape}")
        if not np.isfinite(w.sum()) or w.sum() <= 0:
            return float("nan")

    mean = np.sum(w * observed) / np.sum(w)
    ss_total = np.sum(w * (observed - mean) ** 2)
    if ss_total <= 0:
        return float("nan")
    ss_residual = np.sum(w * (observed - predicted) ** 2)
    return float(max(1.0 - ss_residual / ss_total, floor))


def pearson(left: np.ndarray, right: np.ndarray) -> float:
    """Pearson correlation, ``nan`` where either side is constant."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError(f"shapes disagree: {left.shape} vs {right.shape}")
    if left.shape[0] < 2 or np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def normalized_inverse_rank(
    predicted: Mapping[str, np.ndarray],
    observed: Mapping[str, np.ndarray],
    metric: str = "euclidean",
) -> dict[str, float]:
    """Normalized Inverse Rank: is a prediction nearest to its *own* observed profile?

    For each perturbation, the fraction of the other perturbations whose observed profile is
    *further* from this prediction than its own observed profile is. 1 means the correct profile
    is the nearest of all; 0.5 is chance.

    This is the same question as this project's :func:`~geneflow.evaluation.metrics.
    perturbation_discrimination_score`, and the two agree to within their tie handling — but they
    are not interchangeable and should not be averaged together. Two differences, both from
    following the authors' implementation exactly:

    * NIR is computed on **expression profiles**, ours on control-referenced **effect vectors**.
      Since the same control is subtracted from every vector, a Euclidean ranking is unchanged by
      it, so under ``"euclidean"`` the two orderings coincide. Under Manhattan they need not.
    * Ties count as a loss here (the comparison is strict ``<``), whereas ours splits them. On
      real profiles exact ties essentially never occur, but a degenerate prediction — a model
      that returns the same profile for every gene — scores 0 here and 0.5 under ours. Ours is
      the more informative behaviour and this one is the comparable one.

    Returns a value per perturbation rather than a mean, because DRF is defined per perturbation.
    """
    if metric not in ("euclidean", "manhattan"):
        raise ValueError(f"unknown metric {metric!r}; expected 'euclidean' or 'manhattan'")
    genes = sorted(set(predicted) & set(observed))
    if len(genes) < 2:
        raise ValueError(
            f"NIR ranks a prediction against the other perturbations and needs at least two; "
            f"got {len(genes)}"
        )
    truth = np.stack([np.asarray(observed[g], dtype=np.float64) for g in genes])
    guess = np.stack([np.asarray(predicted[g], dtype=np.float64) for g in genes])
    if guess.shape != truth.shape:
        raise ValueError(f"profile matrices disagree: {guess.shape} vs {truth.shape}")

    scores: dict[str, float] = {}
    for i, gene in enumerate(genes):
        deltas = truth - guess[i]
        if metric == "manhattan":
            distances = np.abs(deltas).sum(axis=1)
        else:
            distances = np.sqrt((deltas**2).sum(axis=1))
        own = distances[i]
        others = np.delete(distances, i)
        scores[gene] = float(np.mean(own < others))
    return scores


# --------------------------------------------------------------------------------------------
# The controls
# --------------------------------------------------------------------------------------------


def technical_duplicate_split(
    n_cells: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Split a perturbation's cells in two: a ground-truth half and a duplicate half.

    The duplicate half is the idealised positive control — "if the experiment were repeated with
    no batch effect, how well would it predict itself". No model can be expected to beat it, so
    where a model does, the metric is reading noise.

    Returns ``(ground_truth_index, duplicate_index)``. The ground-truth half takes the extra cell
    when the count is odd, so the half that everything is scored against is never the smaller one.
    """
    if n_cells < 4:
        raise ValueError(
            f"a technical duplicate needs at least two cells a side, got {n_cells} in total"
        )
    order = rng.permutation(n_cells)
    cut = n_cells // 2
    return order[cut:], order[:cut]


def interpolated_duplicate(
    duplicate_profile: np.ndarray,
    mean_baseline: np.ndarray,
    adjusted_pvalues: np.ndarray,
) -> np.ndarray:
    """The paper's positive control: the duplicate and the mean baseline, blended per gene.

    ``alpha * duplicate + (1 - alpha) * mean_baseline`` with ``alpha = 1 - p_adjusted``. A gene
    with strong evidence of differential expression takes the duplicate's value, because there the
    duplicate's real signal outweighs its sampling noise; a gene with no evidence takes the mean
    baseline's, because there the duplicate is only noise and the mean baseline is an average over
    thousands of cells.

    This matters more for us than it does for them. The duplicate is built from half of each
    perturbation's cells, and on our shallower lines that is a few dozen cells — exactly the
    regime where the authors found the raw duplicate losing to the mean baseline on ~95% of
    perturbations. Interpolating is what keeps the positive control a positive control.

    The p-values must come from a DEG analysis of the **duplicate** half, never the ground-truth
    half: the ground-truth half is what everything is scored against, and letting its statistics
    into the positive control would be scoring a prediction partly built from the answer.
    """
    duplicate_profile = np.asarray(duplicate_profile, dtype=np.float64)
    mean_baseline = np.asarray(mean_baseline, dtype=np.float64)
    adjusted_pvalues = np.asarray(adjusted_pvalues, dtype=np.float64)
    if duplicate_profile.shape != mean_baseline.shape:
        raise ValueError(
            f"duplicate is {duplicate_profile.shape}, mean baseline {mean_baseline.shape}"
        )
    if adjusted_pvalues.shape != duplicate_profile.shape:
        raise ValueError(
            f"p-values are {adjusted_pvalues.shape}, expected {duplicate_profile.shape}"
        )
    alpha = 1.0 - np.clip(adjusted_pvalues, 0.0, 1.0)
    return alpha * duplicate_profile + (1.0 - alpha) * mean_baseline


def mean_baseline(profiles: Sequence[np.ndarray]) -> np.ndarray:
    """The negative control: the average of the training perturbations' mean profiles.

    An average of averages, so every perturbation counts once however many cells it has. Weighting
    by cell count would let the deepest handful of perturbations define the baseline, and depth is
    not random with respect to perturbation strength.
    """
    if len(profiles) == 0:
        raise ValueError("the mean baseline needs at least one training perturbation")
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in profiles])
    return stacked.mean(axis=0)


# --------------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------------


def dynamic_range_fraction(
    positive: float,
    negative: float,
    perfect: float,
    higher_better: bool,
    epsilon: float = 1e-6,
    clip: tuple[float, float] | None = (-1.0, 1.0),
) -> float:
    """What fraction of the ideal range a metric actually resolves, for one perturbation.

    ``(m(positive) - m(negative)) / (m(perfect) - m(negative) + eps)`` — eq. 7 of the paper, with
    the sign handled for lower-is-better metrics. The numerator is the range the metric *realises*
    between a predictor that knows nothing and one that knows a lot; the denominator is the range
    it *could* realise between knowing nothing and being right.

    How to read it. Near 1, the positive control nearly reaches perfection on this metric and the
    metric separates informed from uninformed predictions well. Near 0, an informed predictor and
    an uninformative one score the same, so the metric cannot support a claim either way — and
    this is the case that matters, because a model scoring at the floor under such a metric has
    not been shown to be uninformative, only unmeasured. Negative means the positive control
    scores *worse* than the negative control, which is the pathological case the authors found for
    MSE on weakly-perturbed datasets.

    Clipped to [-1, 1] by default, as the authors do. A DRF above 1 means the positive control
    beat perfection, which cannot happen, and below -1 the magnitude is not interpretable.

    Raises:
        ValueError: If the negative control already scores at or past perfection, which makes the
            denominator meaningless. This is a real condition rather than a numerical one — it
            happens when a metric is degenerate for the baseline chosen, and it is a bug in the
            choice of negative control, so it is raised rather than returned as ``nan``.
    """
    if not np.isfinite(positive) or not np.isfinite(negative):
        return float("nan")
    if higher_better:
        if negative > perfect:
            raise ValueError(
                f"the negative control scores {negative}, past the perfect value {perfect}; the "
                "dynamic range is undefined"
            )
        value = (positive - negative) / ((perfect - negative) + epsilon)
    else:
        if negative < perfect:
            raise ValueError(
                f"the negative control scores {negative}, past the perfect value {perfect}; the "
                "dynamic range is undefined"
            )
        value = (negative - positive) / ((negative - perfect) + epsilon)
    if clip is not None:
        value = float(np.clip(value, clip[0], clip[1]))
    return float(value)


def score_profile(
    predicted: np.ndarray,
    observed: np.ndarray,
    control_mean: np.ndarray,
    perturbed_mean: np.ndarray,
    weights: np.ndarray,
    degs: np.ndarray | None = None,
) -> dict[str, float]:
    """Every per-perturbation calibrated metric for one prediction, except NIR.

    NIR is absent for the same reason discrimination is absent from
    :func:`~geneflow.evaluation.report.score_context`: it is defined against the *other*
    perturbations, so it is computed once over a context rather than once per perturbation.

    Args:
        predicted: The predicted expression profile, ``(n_genes,)``.
        observed: The ground-truth profile — on the evaluation path, the mean of the ground-truth
            half of the cells, never all of them.
        control_mean: Mean control profile, the reference for the ``deltactrl`` metrics.
        perturbed_mean: The mean baseline, the reference for the ``deltapert`` metrics.
        weights: Per-gene DEG weights from :func:`deg_weights`, computed on the ground-truth half.
        degs: Optional boolean mask of top DEGs, for the ``_degs`` variants.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    control_mean = np.asarray(control_mean, dtype=np.float64)
    perturbed_mean = np.asarray(perturbed_mean, dtype=np.float64)
    for name, array in (
        ("observed", observed),
        ("control_mean", control_mean),
        ("perturbed_mean", perturbed_mean),
    ):
        if array.shape != predicted.shape:
            raise ValueError(f"{name} is {array.shape}, expected {predicted.shape}")

    delta_ctrl_pred = predicted - control_mean
    delta_ctrl_true = observed - control_mean
    delta_pert_pred = predicted - perturbed_mean
    delta_pert_true = observed - perturbed_mean

    scores = {
        "mse": float(np.mean((predicted - observed) ** 2)),
        "mae": float(np.mean(np.abs(predicted - observed))),
        "wmse": wmse(predicted, observed, weights),
        "wmae": wmae(predicted, observed, weights),
        "pearson_deltactrl": pearson(delta_ctrl_pred, delta_ctrl_true),
        "pearson_deltapert": pearson(delta_pert_pred, delta_pert_true),
        "r2_deltactrl": weighted_r2(delta_ctrl_true, delta_ctrl_pred),
        "r2_deltapert": weighted_r2(delta_pert_true, delta_pert_pred),
        "weighted_r2_deltactrl": weighted_r2(delta_ctrl_true, delta_ctrl_pred, weights),
        "weighted_r2_deltapert": weighted_r2(delta_pert_true, delta_pert_pred, weights),
    }
    if degs is not None:
        degs = np.asarray(degs, dtype=bool)
        if degs.shape != predicted.shape:
            raise ValueError(f"deg mask is {degs.shape}, expected {predicted.shape}")
        if degs.sum() >= 2:
            scores["mse_degs"] = float(np.mean((predicted[degs] - observed[degs]) ** 2))
            scores["pearson_deltactrl_degs"] = pearson(
                delta_ctrl_pred[degs], delta_ctrl_true[degs]
            )
    return scores
