"""The training loop.

Model selection is on the validation *cell lines*, never on held-out cells of a training line:
the quantity of interest is transfer to a new context, and a loss computed within a seen context
does not track it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.utils.data import DataLoader

from geneflow.conditioning.assembler import ConditioningAssembler
from geneflow.models.flow_matching import ConditionalFlowMatcher
from geneflow.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from geneflow.utils.config import Config

logger = get_logger(__name__)


@dataclass
class TrainerState:
    """Mutable training state, checkpointed alongside the weights."""

    step: int = 0
    epoch: int = 0
    best_metric: float = float("inf")
    history: list[dict[str, float]] = field(default_factory=list)


class Trainer:
    """Trains a :class:`ConditionalFlowMatcher`.

    Args:
        matcher: The flow matching module.
        assembler: Builds conditioning vectors for each batch.
        optimizer: Torch optimizer over the velocity field's parameters.
        scheduler: Optional learning-rate schedule, stepped per optimizer step.
        device: Where to train.
        grad_clip: Max gradient norm; ``None`` disables clipping.
        checkpoint_dir: Where ``last.pt`` and ``best.pt`` are written.
    """

    def __init__(
        self,
        matcher: ConditionalFlowMatcher,
        assembler: ConditioningAssembler,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        device: str = "cuda",
        grad_clip: float | None = 1.0,
        checkpoint_dir: str | Path = "checkpoints",
    ) -> None:
        self.matcher = matcher.to(device)
        self.assembler = assembler
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.grad_clip = grad_clip
        self.checkpoint_dir = Path(checkpoint_dir)
        self.state = TrainerState()

    def train_step(self, batch: object) -> dict[str, float]:
        """One optimizer step. Returns the metrics to log."""
        raise NotImplementedError(
            "Trainer.train_step: assemble conditioning from the batch's cell lines and target "
            "genes, run the matcher, backward, clip, step."
        )

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> dict[str, float]:
        """Evaluate on the validation lines.

        Reports the flow matching loss and the population MMD between predicted and observed
        perturbed cells, per held-out line.
        """
        raise NotImplementedError

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        max_epochs: int,
        patience: int | None = None,
    ) -> TrainerState:
        """Run training to ``max_epochs``, with optional early stopping on the validation metric."""
        raise NotImplementedError

    def save_checkpoint(self, path: str | Path, is_best: bool = False) -> None:
        """Write weights, optimizer state and :class:`TrainerState`."""
        raise NotImplementedError

    @classmethod
    def from_config(cfg: Config) -> Trainer:  # type: ignore[misc]
        """Build a trainer, its model and its conditioning from a config."""
        raise NotImplementedError
