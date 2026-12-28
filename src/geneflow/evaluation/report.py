"""Running predictors over a split and reporting what they scored.

This is the end-to-end path that turns a :class:`~geneflow.models.predictor.PopulationData` into
a table of numbers, and it is deliberately the *same* path for a baseline and for geneFlow: one
split, one set of requests, one scoring function. A floor measured through a separate script is
not a floor, and the usual way "the model beats the control mean" turns out to be an artefact is
that the two were never scored the same way.

Two things are reported, and the second exists because of a question worth keeping in front of
whoever reads the results. :func:`dataset_summary` reports, per context, both the cell count and
the number of usable perturbations. They are different quantities and they drive different
things: cell count governs how well a model fits *that context's* expression distribution — its
baseline, its depth, its batch structure — while perturbation count governs how much it learns
about *genes*, which is the part that transfers. Weighting datasets by cells optimises the first.
Where the two orderings disagree, the weighting is worth revisiting, so the table prints both
rather than the cell count alone.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from geneflow.baselines.factory import BASELINE_KINDS, build_baseline
from geneflow.evaluation.metrics import (
    perturbation_discrimination_score,
    score_populations,
)
from geneflow.evaluation.predictions import evaluate_predictor
from geneflow.models.predictor import (
    CONTROL_LABEL,
    ExperimentKey,
    PerturbationPredictor,
    PopulationData,
)
from geneflow.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ContextSummary:
    """What one cellular context actually contains, past the file's headline cell count.

    Attributes:
        cell_line: The context.
        control_cells: Non-targeting cells available to transport.
        perturbed_cells: Cells across all perturbations.
        perturbations: Usable perturbations — those with an observed population here. After a
            DEG filter has been applied upstream this is the *usable* count, which is the number
            that matters for what a model can learn about genes.
        median_cells_per_perturbation: Where the returns on extra cells flatten out; past a few
            hundred, more cells only sharpen an effect estimate that already exists.
    """

    cell_line: str
    control_cells: int
    perturbed_cells: int
    perturbations: int
    median_cells_per_perturbation: float

    @property
    def total_cells(self) -> int:
        return self.control_cells + self.perturbed_cells


def dataset_summary(data: PopulationData) -> list[ContextSummary]:
    """Cells *and* usable perturbations per context, which are not the same ordering."""
    summaries: list[ContextSummary] = []
    for cell_line in data.cell_lines:
        sizes = [
            int(array.shape[0])
            for key, array in data.perturbed.items()
            if key.cell_line == cell_line
        ]
        summaries.append(
            ContextSummary(
                cell_line=cell_line,
                control_cells=int(data.control[cell_line].shape[0]),
                perturbed_cells=int(sum(sizes)),
                perturbations=len(sizes),
                median_cells_per_perturbation=float(np.median(sizes)) if sizes else 0.0,
            )
        )
    return summaries


def format_summary(summaries: Sequence[ContextSummary]) -> str:
    """The summary as a text table, for a log or a report."""
    header = f"{'context':<24}{'cells':>12}{'controls':>12}{'perturbations':>15}{'median/pert':>13}"
    rows = [
        f"{s.cell_line:<24}{s.total_cells:>12,}{s.control_cells:>12,}"
        f"{s.perturbations:>15,}{s.median_cells_per_perturbation:>13,.0f}"
        for s in summaries
    ]
    return "\n".join([header, *rows])


def _populations(
    predicted_genes: Sequence[str], expression: np.ndarray
) -> dict[str, np.ndarray]:
    """Group a stacked prediction back into ``{target_gene: population}``."""
    grouped: dict[str, list[int]] = {}
    for row, gene in enumerate(predicted_genes):
        grouped.setdefault(gene, []).append(row)
    return {gene: expression[rows] for gene, rows in grouped.items()}


def _mean(values: Sequence[float]) -> float:
    """Mean over the defined values, or ``nan`` when every one is undefined.

    A per-gene metric is ``nan`` where it has no meaning — a flat predicted effect has no
    direction to correlate — and averaging over the rest is right. But a predictor whose every
    perturbation is undefined, which is exactly what a control-copying baseline produces, should
    report ``nan`` and not a warning-shaped zero.
    """
    finite = [value for value in values if not np.isnan(value)]
    return float(np.mean(finite)) if finite else float("nan")


def score_context(
    predicted: Mapping[str, np.ndarray],
    observed: Mapping[str, np.ndarray],
    control: np.ndarray,
    feature_names: Sequence[str] | None = None,
    top_k: int = 100,
    seed: int = 0,
) -> dict[str, float]:
    """Score one context: per-perturbation metrics averaged, plus discrimination over the set.

    Discrimination is computed once over the whole context rather than per perturbation, because
    it asks whether a prediction is closer to its *own* observed effect than to the other
    perturbations' — a question that does not exist for a single perturbation in isolation. It is
    the metric that separates a model carrying perturbation-specific signal from one predicting a
    generic stress response, so it is reported even when only it can be.
    """
    genes = sorted(set(predicted) & set(observed))
    if not genes:
        raise ValueError("nothing in common between the predicted and observed perturbations")

    per_gene = [
        score_populations(
            predicted[gene],
            observed[gene],
            control,
            gene_names=list(feature_names) if feature_names is not None else None,
            top_k=top_k,
            seed=seed,
        )
        for gene in genes
    ]
    scores = {name: _mean([row[name] for row in per_gene]) for name in per_gene[0]}
    scores["n_perturbations"] = float(len(genes))

    if len(genes) >= 2:
        baseline = control.mean(axis=0)
        scores["pert_discrimination"] = perturbation_discrimination_score(
            {gene: predicted[gene].mean(axis=0) - baseline for gene in genes},
            {gene: observed[gene].mean(axis=0) - baseline for gene in genes},
        )
    return scores


def score_predictor(
    predictor: PerturbationPredictor,
    train: PopulationData,
    test: PopulationData,
    cell_line: str,
    target_genes: Iterable[str] | None = None,
    n_cells: int | None = None,
    fit: bool = True,
    top_k: int = 100,
    seed: int = 0,
    control_label: str = CONTROL_LABEL,
) -> dict[str, float]:
    """Fit, predict the held-out context, and score it — the whole comparison in one call."""
    predicted_set, observed_set_ = evaluate_predictor(
        predictor,
        train,
        test,
        cell_line,
        target_genes=target_genes,
        n_cells=n_cells,
        fit=fit,
    )
    predicted = _populations(predicted_set.target_genes, predicted_set.expression)
    observed = _populations(observed_set_.target_genes, observed_set_.expression)
    control = observed.pop(control_label, test.control[cell_line])
    predicted.pop(control_label, None)
    return score_context(
        predicted,
        observed,
        np.asarray(control, dtype=np.float64),
        feature_names=observed_set_.feature_names,
        top_k=top_k,
        seed=seed,
    )


def run_baselines(
    train: PopulationData,
    test: PopulationData,
    cell_line: str,
    kinds: Sequence[str] = BASELINE_KINDS,
    cfg: Mapping[str, object] | None = None,
    target_genes: Iterable[str] | None = None,
    n_cells: int | None = None,
    top_k: int = 100,
    seed: int = 0,
    gene_features: Mapping[str, object] | None = None,
) -> dict[str, dict[str, float]]:
    """Score several baselines on the same split, keyed by ``model.kind``.

    A baseline that needs an external knowledge asset — ``linear``, and ``nearest_neighbour``
    with feature or graph similarity — is skipped with a warning rather than failing the run, so
    a first pass on real data reports the floors that are actually available instead of nothing.
    Pass ``gene_features`` to run those: ``{gene: vector}`` from a conditioning source, which is
    what turns nearest-neighbour from "copy the most similar measured effect" into the actual
    floor for the gene-knowledge conditioning — same information, no model.
    """
    results: dict[str, dict[str, float]] = {}
    for kind in kinds:
        try:
            predictor = build_baseline(kind, cfg, seed=seed, gene_features=gene_features)
        except ValueError as error:
            logger.warning("skipping %s: %s", kind, error)
            continue
        results[kind] = score_predictor(
            predictor,
            train,
            test,
            cell_line,
            target_genes=target_genes,
            n_cells=n_cells,
            top_k=top_k,
            seed=seed,
        )
        logger.info(
            "%s on %s: delta_pearson=%.3f pert_discrimination=%s",
            kind,
            cell_line,
            results[kind].get("delta_pearson", float("nan")),
            f"{results[kind]['pert_discrimination']:.3f}"
            if "pert_discrimination" in results[kind]
            else "n/a",
        )
    return results


def format_scores(results: Mapping[str, Mapping[str, float]]) -> str:
    """The score table as text, metrics down the side and predictors across the top."""
    if not results:
        return "no results"
    names = list(results)
    metrics = sorted({metric for row in results.values() for metric in row})
    width = max(len(metric) for metric in metrics) + 2
    header = f"{'metric':<{width}}" + "".join(f"{name:>22}" for name in names)
    rows = [
        f"{metric:<{width}}"
        + "".join(f"{results[name].get(metric, float('nan')):>22.4f}" for name in names)
        for metric in metrics
    ]
    return "\n".join([header, *rows])


def split_for_context(
    data: PopulationData, cell_line: str
) -> tuple[PopulationData, PopulationData]:
    """Leave-one-context-out: everything else to train on, that context to be scored.

    The held-out side keeps its own control population, because a model predicting an unseen
    context is given exactly that and nothing more.
    """
    if cell_line not in data.control:
        raise KeyError(f"{cell_line!r} is not in this data")
    train = data.subset(exclude_cell_lines=[cell_line])
    test = data.subset(cell_lines=[cell_line])
    if not train.perturbed:
        raise ValueError(
            f"holding out {cell_line!r} leaves no training perturbations; it is the only context "
            "with observed populations"
        )
    return train, test


def split_for_perturbations(
    data: PopulationData,
    cell_line: str,
    test_perturbations: Sequence[str],
) -> tuple[PopulationData, PopulationData]:
    """Held-out perturbations within one context, which is the KOLF2.1J question.

    The same context appears on both sides — that is the point, since the model is meant to know
    the context and not the perturbation — so the split is on the target gene and the control
    population is shared.
    """
    held_out = set(test_perturbations)
    if not held_out:
        raise ValueError("no perturbations to hold out")
    observed = {
        key.target_gene for key in data.perturbed if key.cell_line == cell_line
    }
    missing = sorted(held_out - observed)
    if missing:
        raise KeyError(f"{cell_line!r} has no observed population for {missing[:5]}")

    control = {cell_line: data.control[cell_line]}
    train = PopulationData(
        control=dict(control),
        perturbed={
            key: array
            for key, array in data.perturbed.items()
            if key.cell_line == cell_line and key.target_gene not in held_out
        },
        feature_names=data.feature_names,
    )
    test = PopulationData(
        control=dict(control),
        perturbed={
            ExperimentKey(cell_line, gene): data.perturbed[ExperimentKey(cell_line, gene)]
            for gene in sorted(held_out)
        },
        feature_names=data.feature_names,
    )
    if not train.perturbed:
        raise ValueError("holding out those perturbations leaves nothing to train on")
    return train, test
