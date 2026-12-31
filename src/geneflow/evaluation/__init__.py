"""Evaluation on held-out cell contexts.

Our own metrics are for development, because they are fast enough to watch during training.
The reported numbers come from Arc's cell-eval2 (:mod:`geneflow.evaluation.cell_eval`), which
is what the challenge scores.
"""

from geneflow.evaluation.ablation import (
    AblationPlan,
    AblationResults,
    RunSpec,
    screen_by_masking,
)
from geneflow.evaluation.cell_eval import (
    build_run_command,
    prepare_counts,
    write_predictions,
)
from geneflow.evaluation.evaluate import evaluate_context, evaluate_split
from geneflow.evaluation.metrics import (
    check_metric_convention,
    delta_correlation,
    differential_expression_overlap,
    perturbation_discrimination,
    perturbation_discrimination_score,
    population_wasserstein,
    score_populations,
    wasserstein_similarity,
)
from geneflow.evaluation.predictions import (
    PredictionSet,
    build_requests,
    evaluate_predictor,
    observed_set,
    run_predictor,
)
from geneflow.evaluation.report import (
    ContextSummary,
    dataset_summary,
    format_scores,
    format_summary,
    run_baselines,
    score_context,
    score_predictor,
    split_for_context,
    split_for_perturbations,
)

__all__ = [
    "AblationPlan",
    "AblationResults",
    "RunSpec",
    "screen_by_masking",
    "build_run_command",
    "prepare_counts",
    "write_predictions",
    "evaluate_context",
    "evaluate_split",
    "PredictionSet",
    "build_requests",
    "run_predictor",
    "observed_set",
    "evaluate_predictor",
    "population_wasserstein",
    "delta_correlation",
    "differential_expression_overlap",
    "check_metric_convention",
    "perturbation_discrimination",
    "perturbation_discrimination_score",
    "wasserstein_similarity",
    "score_populations",
    "ContextSummary",
    "dataset_summary",
    "format_summary",
    "format_scores",
    "run_baselines",
    "score_context",
    "score_predictor",
    "split_for_context",
    "split_for_perturbations",
]
