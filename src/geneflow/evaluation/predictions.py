"""Turning any predictor's output into the pair of files cell-eval2 scores.

One function does the run — :func:`run_predictor` — and it does not know or care whether it was
handed geneFlow or a one-line baseline. Both produce a :class:`PredictionSet`, both go through
:func:`geneflow.evaluation.cell_eval.write_predictions`, and both are scored by the command
:func:`geneflow.evaluation.cell_eval.build_run_command` builds. The observed side is assembled by
the same code path (:func:`observed_set`), so the predicted and real files cannot disagree about
gene order, the control label or which perturbations were included.

The control cells are written into the prediction file too, carrying the control label, because
cell-eval2 needs them on both sides to compute an effect at all.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from geneflow.evaluation.cell_eval import (
    DEFAULT_PERT_COL,
    MIN_CELLS_PER_PERTURBATION,
    check_cells_per_perturbation,
    prepare_counts,
    write_predictions,
)
from geneflow.models.predictor import (
    CONTROL_LABEL,
    PerturbationPredictor,
    PopulationData,
    PredictionRequest,
)
from geneflow.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class PredictionSet:
    """A predicted (or observed) population for one held-out context, ready to be written.

    Attributes:
        expression: Shape ``(n_cells, n_features)``.
        target_genes: One label per cell; control cells carry ``control_label``.
        cell_lines: One cell line per cell. Kept so a multi-line file stays traceable even
            though cell-eval2 scores one context at a time.
        feature_names: Gene symbols, length ``n_features``.
        control_label: The non-targeting label used in ``target_genes``.
    """

    expression: np.ndarray
    target_genes: list[str]
    cell_lines: list[str]
    feature_names: list[str]
    control_label: str = CONTROL_LABEL

    def __post_init__(self) -> None:
        n_cells = self.expression.shape[0]
        if len(self.target_genes) != n_cells or len(self.cell_lines) != n_cells:
            raise ValueError(
                f"{n_cells} cells but {len(self.target_genes)} target genes and "
                f"{len(self.cell_lines)} cell lines"
            )
        if self.expression.shape[1] != len(self.feature_names):
            raise ValueError(
                f"{self.expression.shape[1]} columns but {len(self.feature_names)} feature names"
            )

    @property
    def n_cells(self) -> int:
        return int(self.expression.shape[0])

    @property
    def perturbations(self) -> list[str]:
        return sorted({gene for gene in self.target_genes if gene != self.control_label})

    def thin_perturbations(
        self, minimum: int = MIN_CELLS_PER_PERTURBATION
    ) -> dict[str, int]:
        """Perturbations with too few cells for cell-eval2's cell-level checks."""
        return check_cells_per_perturbation(
            self.target_genes, control_label=self.control_label, minimum=minimum
        )

    def to_h5ad(
        self,
        path: str | Path,
        reference_genes: Sequence[str] | None = None,
        input_type: str = "counts",
        counts_mode: str = "none",
        seed: int = 0,
        pert_col: str = DEFAULT_PERT_COL,
    ) -> Path:
        """Write the ``.h5ad`` cell-eval2 reads.

        Args:
            path: Destination.
            reference_genes: The real file's gene order; checked against when given.
            input_type: Declared to cell-eval2.
            counts_mode: How to reconcile fractional predictions with
                ``input_type="counts"`` — ``"sample"``, ``"round"`` or ``"none"``. See
                :func:`geneflow.evaluation.cell_eval.prepare_counts`; this is a modelling
                choice, and ``"none"`` with ``input_type="counts"`` is refused rather than
                silently rounded.
            seed: Seed for ``counts_mode="sample"``.
            pert_col: The obs column holding the target gene.
        """
        expression = self.expression
        if counts_mode != "none":
            expression = prepare_counts(
                expression, counts_mode, rng=np.random.default_rng(seed)
            )
        thin = self.thin_perturbations()
        if thin:
            logger.warning(
                "%d perturbation(s) below %d cells, so cell-eval2 will skip their cell-level "
                "checks (e.g. %s); transport more control cells",
                len(thin),
                MIN_CELLS_PER_PERTURBATION,
                ", ".join(f"{gene}={n}" for gene, n in list(thin.items())[:3]),
            )
        return write_predictions(
            path,
            expression,
            target_genes=self.target_genes,
            gene_names=self.feature_names,
            reference_genes=reference_genes,
            input_type=input_type,
            pert_col=pert_col,
        )


def _feature_names(data: PopulationData) -> list[str]:
    if data.feature_names is not None:
        return list(data.feature_names)
    return [f"feature_{i}" for i in range(data.n_features)]


def build_requests(
    data: PopulationData,
    cell_line: str,
    target_genes: Iterable[str] | None = None,
    n_cells: int | None = None,
) -> list[PredictionRequest]:
    """One request per held-out perturbation in ``cell_line``.

    The control population passed to every request is that line's own, which is the only thing a
    model is given about a context it has never trained on.

    Args:
        data: The held-out side of the split, holding the observed populations to score against.
        cell_line: The context to predict.
        target_genes: Which perturbations; ``None`` takes every one observed in that line.
        n_cells: Cells to predict per perturbation; ``None`` matches the control population's
            size. Keep it at or above :data:`cell_eval.MIN_CELLS_PER_PERTURBATION`.
    """
    if cell_line not in data.control:
        raise KeyError(f"no control population for {cell_line!r}")
    observed = {key.target_gene for key in data.perturbed if key.cell_line == cell_line}
    genes = sorted(observed if target_genes is None else set(target_genes))
    missing = sorted(set(genes) - observed) if target_genes is not None else []
    if missing:
        raise KeyError(f"{cell_line!r} has no observed population for {missing[:5]}")
    control = data.control[cell_line]
    return [
        PredictionRequest(
            cell_line=cell_line, target_gene=gene, control=control, n_cells=n_cells
        )
        for gene in genes
    ]


def run_predictor(
    predictor: PerturbationPredictor,
    requests: Sequence[PredictionRequest],
    feature_names: Sequence[str],
    include_control: bool = True,
    control_label: str = CONTROL_LABEL,
) -> PredictionSet:
    """Predict every request and stack the result into one :class:`PredictionSet`.

    Args:
        predictor: Already fitted on the training side of the split.
        requests: From :func:`build_requests`.
        feature_names: Column names, checked against each prediction's width.
        include_control: Append the context's control cells under ``control_label``. cell-eval2
            needs them; they are added once per cell line, not once per request.
        control_label: The non-targeting label.
    """
    if not requests:
        raise ValueError("no requests to predict")
    blocks: list[np.ndarray] = []
    genes: list[str] = []
    lines: list[str] = []

    for request in requests:
        predicted = np.asarray(predictor.predict(request), dtype=np.float32)
        if predicted.shape != (request.size, len(feature_names)):
            raise ValueError(
                f"{type(predictor).__name__} returned {tuple(predicted.shape)} for "
                f"{request.key}, expected {(request.size, len(feature_names))}"
            )
        blocks.append(predicted)
        genes.extend([request.target_gene] * request.size)
        lines.extend([request.cell_line] * request.size)

    if include_control:
        seen: set[str] = set()
        for request in requests:
            if request.cell_line in seen:
                continue
            seen.add(request.cell_line)
            control = np.asarray(request.control, dtype=np.float32)
            blocks.append(control)
            genes.extend([control_label] * control.shape[0])
            lines.extend([request.cell_line] * control.shape[0])

    return PredictionSet(
        expression=np.concatenate(blocks, axis=0),
        target_genes=genes,
        cell_lines=lines,
        feature_names=list(feature_names),
        control_label=control_label,
    )


def observed_set(
    data: PopulationData,
    cell_line: str,
    target_genes: Iterable[str] | None = None,
    include_control: bool = True,
    control_label: str = CONTROL_LABEL,
) -> PredictionSet:
    """The real populations for a context, assembled exactly like a prediction.

    This is the ``-ar real.h5ad`` side. Built here rather than read from the raw file so that
    both sides of a scoring run share one definition of gene order and of which perturbations
    were in scope.
    """
    if cell_line not in data.control:
        raise KeyError(f"no control population for {cell_line!r}")
    observed = {key.target_gene for key in data.perturbed if key.cell_line == cell_line}
    genes = sorted(observed if target_genes is None else set(target_genes) & observed)

    populations = {
        key.target_gene: array
        for key, array in data.perturbed.items()
        if key.cell_line == cell_line
    }
    blocks: list[np.ndarray] = []
    labels: list[str] = []
    for gene in genes:
        population = np.asarray(populations[gene], dtype=np.float32)
        blocks.append(population)
        labels.extend([gene] * population.shape[0])
    if include_control:
        control = np.asarray(data.control[cell_line], dtype=np.float32)
        blocks.append(control)
        labels.extend([control_label] * control.shape[0])
    if not blocks:
        raise ValueError(f"nothing observed for {cell_line!r}")

    return PredictionSet(
        expression=np.concatenate(blocks, axis=0),
        target_genes=labels,
        cell_lines=[cell_line] * sum(block.shape[0] for block in blocks),
        feature_names=_feature_names(data),
        control_label=control_label,
    )


def evaluate_predictor(
    predictor: PerturbationPredictor,
    train: PopulationData,
    test: PopulationData,
    cell_line: str,
    target_genes: Iterable[str] | None = None,
    n_cells: int | None = None,
    fit: bool = True,
) -> tuple[PredictionSet, PredictionSet]:
    """Fit on the training split, predict the held-out context, and return both sides.

    The whole comparison in one call, and the only call a results script needs::

        predicted, real = evaluate_predictor(build_predictor(cfg), train, test, "HepG2")
        predicted.to_h5ad("pred.h5ad", reference_genes=real.feature_names, counts_mode="sample")
        real.to_h5ad("real.h5ad")

    Args:
        predictor: Any :class:`~geneflow.models.predictor.PerturbationPredictor`.
        train: The training side of the split. A baseline learns its effects from this and
            nothing else.
        test: The held-out side, which supplies the control cells and the observed populations.
        cell_line: The held-out context.
        target_genes: Which perturbations to score; ``None`` takes every one observed.
        n_cells: Cells per predicted perturbation.
        fit: Set ``False`` for an already-fitted predictor, such as a trained geneFlow.

    Returns:
        ``(predicted, observed)``, both as :class:`PredictionSet`.
    """
    if fit:
        predictor.fit(train)
    requests = build_requests(test, cell_line, target_genes=target_genes, n_cells=n_cells)
    predicted = run_predictor(predictor, requests, _feature_names(test))
    real = observed_set(test, cell_line, target_genes=[r.target_gene for r in requests])
    logger.info(
        "%s: %d perturbations in %s, %d predicted cells against %d observed",
        predictor.name,
        len(requests),
        cell_line,
        predicted.n_cells,
        real.n_cells,
    )
    return predicted, real
