"""Metrics for predicted perturbation responses.

Three things are worth measuring and they disagree often enough to be reported together:

* whether the predicted *population* matches the observed one (Wasserstein, MMD);
* whether the predicted *effect* — perturbed minus control — points the right way
  (delta correlation, DE overlap);
* whether the prediction is specific to the perturbation rather than a generic stress response
  (perturbation discrimination). This is the one that matters most here, since the poster's
  finding is precisely that transfer carries perturbation-specific signal.

These are a **screen**, not the reported numbers. The numbers that go in the thesis come from
cell-eval2's ``vcc2026`` preset (:mod:`geneflow.evaluation.cell_eval`), which scores a written
``.h5ad`` with its own definitions. The point of having them here is that they run in-process on
a :class:`~geneflow.models.predictor.PopulationData` with no subprocess and no file, so a baseline
can be scored during development and a regression caught before a cluster job. Where a definition
here could plausibly differ from cell-eval2's, the docstring says so.
"""

from __future__ import annotations

import numpy as np


def population_wasserstein(
    predicted: np.ndarray,
    observed: np.ndarray,
    n_projections: int = 256,
    seed: int = 0,
) -> float:
    """Sliced Wasserstein-2 distance between two cell populations.

    The exact multivariate optimal transport cost is not worth computing over 18,000 genes and
    tens of thousands of cells. Slicing projects both populations onto random unit vectors, where
    the 1-D cost is a sorted difference, and averages. The two populations need not have the same
    number of cells: each projection is compared at shared quantiles rather than cell for cell,
    which is also what lets a predicted population of 1,000 cells be scored against an observed
    one of 300.

    Args:
        predicted: Shape ``(n_pred, n_features)``.
        observed: Shape ``(n_obs, n_features)``; need not match ``n_pred``.
        n_projections: Random 1-D projections to average over.
        seed: Seed for the projections.

    Returns:
        The distance, in the units of the input. Zero means the populations coincide.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    if predicted.ndim != 2 or observed.ndim != 2:
        raise ValueError("populations must be 2-D (n_cells, n_features)")
    if predicted.shape[1] != observed.shape[1]:
        raise ValueError(
            f"populations disagree on feature count: {predicted.shape[1]} vs {observed.shape[1]}"
        )
    if predicted.shape[0] == 0 or observed.shape[0] == 0:
        raise ValueError("cannot compare an empty population")

    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(predicted.shape[1], n_projections))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)

    # Shared quantile grid, so unequal population sizes compare at the same points of the
    # distribution rather than being truncated to the smaller one.
    n_quantiles = min(predicted.shape[0], observed.shape[0], 1000)
    quantiles = (np.arange(n_quantiles) + 0.5) / n_quantiles

    left = np.quantile(np.sort(predicted @ directions, axis=0), quantiles, axis=0)
    right = np.quantile(np.sort(observed @ directions, axis=0), quantiles, axis=0)
    squared = np.mean((left - right) ** 2, axis=0)
    return float(np.sqrt(squared.mean()))


def delta_correlation(
    predicted: np.ndarray,
    observed: np.ndarray,
    control: np.ndarray,
    method: str = "pearson",
) -> float:
    """Correlation between predicted and observed mean effect vectors.

    The effect is the mean perturbed profile minus the mean control profile. Correlating effects
    rather than profiles removes the cell line's baseline, which otherwise dominates and makes a
    model that merely reproduces the control look good.

    Args:
        predicted: Predicted population, ``(n_pred, n_features)``.
        observed: Observed population, ``(n_obs, n_features)``.
        control: The context's control population, ``(n_control, n_features)``. The *same*
            control is subtracted from both sides: using the predicted population's own control
            would cancel exactly the error being measured.
        method: ``"pearson"`` or ``"spearman"``. Spearman is the more honest one when a handful
            of strongly moved genes would otherwise carry the coefficient.

    Returns:
        The correlation, or ``nan`` where an effect vector is constant and the coefficient is
        undefined. ``nan`` rather than 0.0 deliberately: a flat prediction is a degenerate run to
        be noticed, not a score of no correlation to be averaged in.
    """
    if method not in ("pearson", "spearman"):
        raise ValueError(f"unknown method {method!r}; expected 'pearson' or 'spearman'")
    baseline = np.asarray(control, dtype=np.float64).mean(axis=0)
    left = np.asarray(predicted, dtype=np.float64).mean(axis=0) - baseline
    right = np.asarray(observed, dtype=np.float64).mean(axis=0) - baseline
    if left.shape != right.shape:
        raise ValueError(f"effect vectors disagree: {left.shape} vs {right.shape}")
    if method == "spearman":
        left = _rank(left)
        right = _rank(right)
    if np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _rank(values: np.ndarray) -> np.ndarray:
    """Average ranks, so ties do not fabricate an ordering."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.shape[0], dtype=np.float64)
    ranks[order] = np.arange(values.shape[0], dtype=np.float64)
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if unique.shape[0] != values.shape[0]:
        sums = np.zeros(unique.shape[0], dtype=np.float64)
        np.add.at(sums, inverse, ranks)
        ranks = (sums / counts)[inverse]
    return ranks


def differential_expression_overlap(
    predicted: np.ndarray,
    observed: np.ndarray,
    control: np.ndarray,
    gene_names: list[str],
    top_k: int = 100,
    signed: bool = True,
) -> dict[str, float]:
    """Overlap between the predicted and observed top differentially expressed genes.

    "Differentially expressed" here means *largest mean shift from control*, ranked by absolute
    effect. It is not a statistical test: no per-gene variance, no multiple testing. cell-eval2
    runs a real DE test, so treat this as an ordering screen and not as the DE overlap that gets
    reported.

    Args:
        predicted: Predicted population, ``(n_pred, n_features)``.
        observed: Observed population, ``(n_obs, n_features)``.
        control: The context's control population.
        gene_names: Column names, length ``n_features``.
        top_k: How many genes each side nominates.
        signed: Require the two sides to agree on the direction of the shift, not merely that the
            gene moved. A prediction that moves the right genes the wrong way is wrong, and the
            unsigned overlap hides that.

    Returns:
        ``{"precision": ..., "recall": ..., "jaccard": ...}`` over the top ``top_k`` genes.
    """
    baseline = np.asarray(control, dtype=np.float64).mean(axis=0)
    left = np.asarray(predicted, dtype=np.float64).mean(axis=0) - baseline
    right = np.asarray(observed, dtype=np.float64).mean(axis=0) - baseline
    if left.shape[0] != len(gene_names):
        raise ValueError(f"{left.shape[0]} features but {len(gene_names)} gene names")

    k = min(top_k, left.shape[0])
    if k <= 0:
        raise ValueError("top_k must be positive")
    predicted_top = set(np.argsort(-np.abs(left), kind="stable")[:k].tolist())
    observed_top = set(np.argsort(-np.abs(right), kind="stable")[:k].tolist())
    shared = predicted_top & observed_top
    if signed:
        shared = {i for i in shared if np.sign(left[i]) == np.sign(right[i])}

    union = len(predicted_top | observed_top)
    return {
        "precision": len(shared) / len(predicted_top),
        "recall": len(shared) / len(observed_top),
        "jaccard": len(shared) / union if union else 0.0,
    }


def perturbation_discrimination(
    predicted: dict[str, np.ndarray],
    observed: dict[str, np.ndarray],
    metric: str = "manhattan",
) -> float:
    """How well a prediction identifies its own perturbation among the others.

    For each target gene, rank all observed effect vectors in the held-out context by distance to
    the predicted one, and take the normalised rank of the correct gene. 0 is perfect, 0.5 is
    chance. A model that predicts a shared stress response scores near chance however well it
    matches the population.

    Args:
        predicted: ``{target_gene: effect_vector}`` for the held-out context.
        observed: ``{target_gene: effect_vector}``, same keys.
        metric: ``"manhattan"`` or ``"euclidean"``. Manhattan is the default because it is what
            the Virtual Cell Challenge's own discrimination score uses; a local number computed
            under a different distance would not be comparable with the reported one.

    Returns:
        Mean normalised rank over the genes in ``predicted``, lower being better.
    """
    if metric not in ("manhattan", "euclidean"):
        raise ValueError(f"unknown metric {metric!r}; expected 'manhattan' or 'euclidean'")
    missing = sorted(set(predicted) - set(observed))
    if missing:
        raise KeyError(f"no observed effect for {missing[:5]}")
    if len(observed) < 2:
        raise ValueError(
            "discrimination needs at least two observed perturbations to rank against; with one "
            "there is nothing to be specific about"
        )

    genes = sorted(observed)
    matrix = np.stack([np.asarray(observed[gene], dtype=np.float64) for gene in genes])
    index = {gene: i for i, gene in enumerate(genes)}

    ranks: list[float] = []
    for gene, vector in predicted.items():
        vector = np.asarray(vector, dtype=np.float64)
        if vector.shape[0] != matrix.shape[1]:
            raise ValueError(
                f"{gene}: predicted effect has {vector.shape[0]} features, observed has "
                f"{matrix.shape[1]}"
            )
        deltas = matrix - vector
        if metric == "manhattan":
            distances = np.abs(deltas).sum(axis=1)
        else:
            distances = np.linalg.norm(deltas, axis=1)
        target = index[gene]
        # Count strictly closer, plus half the ties, so a model that cannot separate two
        # perturbations scores between them rather than being rewarded by argsort order.
        closer = int(np.sum(distances < distances[target]))
        tied = int(np.sum(distances == distances[target])) - 1
        ranks.append((closer + 0.5 * tied) / (len(genes) - 1))
    return float(np.mean(ranks))


#: Metric keys from before every metric was oriented higher-is-better. A results file carrying one
#: of these holds numbers in the opposite convention, so it is refused rather than read: a stored
#: 0.477 silently becoming 0.523 is the same failure as a basis reused across a changed gene axis.
SUPERSEDED_METRIC_KEYS = {
    "discrimination": "pert_discrimination",
    "wasserstein": "wasserstein_similarity",
}


def perturbation_discrimination_score(
    predicted: dict[str, np.ndarray],
    observed: dict[str, np.ndarray],
    metric: str = "manhattan",
) -> float:
    """:func:`perturbation_discrimination`, oriented so that higher is better.

    ``1 - rank``. Chance stays at 0.5, because the rank it is built from is symmetric about 0.5;
    1 means the correct gene ranks first every time, and 0 means it ranks last every time.

    This is a separate name rather than a changed sign under the old one on purpose. Numbers in
    the old convention are already written into result files and quoted in text, and the two
    conventions are indistinguishable by inspection: 0.477 and 0.523 are both plausible
    discriminations. Renaming makes a stale file fail loudly instead of reading as current.

    The Virtual Cell Challenge reports its own discrimination higher-is-better too, so this is
    also the orientation that can sit beside a published number without inverting one of them.
    """
    return 1.0 - perturbation_discrimination(predicted, observed, metric=metric)


def wasserstein_similarity(distance: float) -> float:
    """A sliced-Wasserstein distance as a higher-is-better similarity: ``1 / (1 + d)``.

    Bounded in (0, 1], 1 meaning the two populations coincide. The transform is monotone, so it
    preserves every ranking the distance gives, but it is NOT linear: a gap between two large
    similarities corresponds to a smaller gap in distance than the same gap between two small
    ones. It is invertible -- ``d = 1 / s - 1`` -- so nothing is lost by reporting only this;
    where the distance in its own units is wanted, recover it or call
    :func:`population_wasserstein` directly.
    """
    if distance < 0:
        raise ValueError(f"a distance cannot be negative, got {distance}")
    return 1.0 / (1.0 + distance)


def check_metric_convention(scores: dict[str, float], source: str = "scores") -> None:
    """Raise if ``scores`` carries keys from the lower-is-better era.

    Args:
        scores: A metrics mapping, e.g. one loaded from a results JSON.
        source: What to name in the error, usually the file path.

    Raises:
        ValueError: If any superseded key is present.
    """
    stale = sorted(set(scores) & set(SUPERSEDED_METRIC_KEYS))
    if stale:
        renames = ", ".join(f"{key} -> {SUPERSEDED_METRIC_KEYS[key]}" for key in stale)
        raise ValueError(
            f"{source} carries metric keys from before every metric was oriented "
            f"higher-is-better ({renames}). Its numbers are in the opposite convention and must "
            "be recomputed, not reinterpreted: the two conventions look identical in a table."
        )


def score_populations(
    predicted: np.ndarray,
    observed: np.ndarray,
    control: np.ndarray,
    gene_names: list[str] | None = None,
    top_k: int = 100,
    seed: int = 0,
) -> dict[str, float]:
    """Every per-perturbation metric in one call, for one ``(prediction, observation)`` pair.

    Discrimination is absent here by construction: it compares a perturbation against the *other*
    perturbations in the context, so it is computed once per context from
    :func:`perturbation_discrimination`, not once per perturbation.
    """
    distance = population_wasserstein(predicted, observed, seed=seed)
    scores = {
        # The similarity only. Every reported metric is higher-is-better without exception, and
        # the distance is not lost by leaving it out: 1/(1+d) is invertible, so d = 1/s - 1
        # recovers it exactly. Reporting both would put one lower-is-better column back in every
        # table, which is the thing this convention exists to remove. Call
        # `population_wasserstein` directly where the distance in its own units is wanted.
        "wasserstein_similarity": wasserstein_similarity(distance),
        "delta_pearson": delta_correlation(predicted, observed, control),
        "delta_spearman": delta_correlation(predicted, observed, control, method="spearman"),
    }
    if gene_names is not None:
        overlap = differential_expression_overlap(
            predicted, observed, control, gene_names, top_k=top_k
        )
        scores[f"de_jaccard_top{top_k}"] = overlap["jaccard"]
        scores[f"de_precision_top{top_k}"] = overlap["precision"]
    return scores
