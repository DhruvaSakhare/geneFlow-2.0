"""Evaluation on held-out cell contexts."""

from geneflow.evaluation.evaluate import evaluate_context, evaluate_split
from geneflow.evaluation.metrics import (
    delta_correlation,
    differential_expression_overlap,
    perturbation_discrimination,
    population_wasserstein,
)

__all__ = [
    "evaluate_context",
    "evaluate_split",
    "population_wasserstein",
    "delta_correlation",
    "differential_expression_overlap",
    "perturbation_discrimination",
]
