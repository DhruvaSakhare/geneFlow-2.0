"""Evaluation entry points."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from geneflow.data.splits import SplitSpec
from geneflow.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from geneflow.utils.config import Config

logger = get_logger(__name__)


def evaluate_context(
    checkpoint: str | Path,
    cfg: Config,
    cell_line: str,
    target_genes: list[str] | None = None,
) -> dict[str, float]:
    """Evaluate a trained model on one held-out cell line.

    For each target gene, transports that line's control cells, decodes them, and compares the
    predicted population with the observed one.

    Args:
        checkpoint: Path to the trained checkpoint.
        cfg: The config the model was trained with.
        cell_line: The held-out line.
        target_genes: Which perturbations to score; ``None`` scores every one available in that
            line.

    Returns:
        Metric name to value, averaged over target genes.
    """
    raise NotImplementedError


def evaluate_split(
    checkpoint: str | Path, cfg: Config, split: SplitSpec
) -> dict[str, dict[str, float]]:
    """Evaluate on every test line in a split, keyed by line."""
    return {
        line: evaluate_context(checkpoint, cfg, line) for line in split.test_lines
    }


def ablate_conditioning(
    checkpoint: str | Path,
    cfg: Config,
    cell_line: str,
    blocks: list[str],
) -> dict[str, dict[str, float]]:
    """Re-evaluate with each named conditioning block zeroed in turn.

    Uses :meth:`geneflow.conditioning.assembler.ConditioningVector.zero_block`, so no retraining
    is needed; this measures how much the trained model *relies* on a layer, not how much a model
    trained without it would lose.
    """
    raise NotImplementedError
