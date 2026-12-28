"""The training loop.

Model selection is on the validation *cell lines*, never on held-out cells of a training line:
the quantity of interest is transfer to a new context, and a loss computed within a seen context
does not track it. The same rule applies perturbation-wise on KOLF2.1J, which is a single line:
selection is on held-out *perturbations*, so the monitored metric is still measured on something
the gradient never saw.

Two things here exist because of the cluster rather than the model. Checkpoints are written every
epoch and every ``checkpoint_every_steps`` steps, and the resume path restores weights, optimizer,
schedule, RNG and :class:`TrainerState` together — a 72 h wall-time kill on gpua100 should cost one
epoch, not a run. And the monitored metric is a population distance, not the regression loss: a
field can fit the velocities and still transport the population to the wrong place.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from geneflow.conditioning.assembler import ConditioningAssembler, ConditioningVector
from geneflow.conditioning.tokens import ConditioningTokens
from geneflow.evaluation.metrics import perturbation_discrimination_score
from geneflow.models.flow_matching import ConditionalFlowMatcher
from geneflow.models.sampler import FlowSampler
from geneflow.models.velocity_field import CrossAttentionVelocityField, VelocityField
from geneflow.training.losses import energy_distance, population_mmd
from geneflow.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from geneflow.utils.config import Config

logger = get_logger(__name__)

#: Version tag written into every checkpoint, so a format change fails loudly rather than
#: loading garbage into a half-matching state dict.
CHECKPOINT_FORMAT = 1

#: Freeze policies. ``none`` is the default everywhere, including fine-tuning: see
#: :func:`apply_freeze_policy`.
FREEZE_POLICIES = ("none", "conditioning", "field")


@dataclass
class TrainerState:
    """Mutable training state, checkpointed alongside the weights."""

    step: int = 0
    epoch: int = 0
    best_metric: float = float("inf")
    history: list[dict[str, float]] = field(default_factory=list)
    #: Epochs since ``best_metric`` last improved; carried in the checkpoint so a resumed run
    #: does not silently reset the early-stopping clock.
    epochs_without_improvement: int = 0
    #: Step at which ``best_metric`` was reached, for the run report.
    best_step: int = 0
    #: Set once early stopping has fired, so a resume does not restart a finished run.
    stopped_early: bool = False


@dataclass
class ConditioningBatch:
    """Whatever the velocity field takes, plus the tokens when there are any.

    Attributes:
        cond: The argument passed straight to the field — a
            :class:`~geneflow.conditioning.tokens.ConditioningTokens` for the cross-attention
            field, a ``(batch, cond_dim)`` tensor for the FiLM one.
        tokens: The same tokens again when the field is the cross-attention one, so that an
            ablation can mask a layer by name without re-deriving the type.
    """

    cond: Any
    tokens: Any | None = None


def _module_parameters(obj: object) -> list[torch.nn.Parameter]:
    """Every parameter of ``obj`` if it is a module, otherwise nothing.

    Conditioning sources are a mixed bag: most are frozen lookup tables with no parameters at
    all, while the GNN over STRING is a real module trained with the flow matching loss. Freezing
    "the conditioning" has to mean the second kind, and has to be a no-op for the first.
    """
    if isinstance(obj, torch.nn.Module):
        return list(obj.parameters())
    return []


def conditioning_parameters(
    matcher: ConditionalFlowMatcher, assembler: ConditioningAssembler | None
) -> list[torch.nn.Parameter]:
    """The parameters that encode the conditioning rather than the transport.

    That is the per-layer tokenizer inside the cross-attention field plus any conditioning source
    that is itself a module (the STRING GNN). The cross-attention blocks are *not* included: they
    read the tokens, they do not produce them, and freezing them would freeze the transport.
    """
    params: list[torch.nn.Parameter] = []
    tokenizer = getattr(matcher.field, "tokenizer", None)
    params.extend(_module_parameters(tokenizer))
    for source in getattr(assembler, "sources", []) or []:
        params.extend(_module_parameters(source))
    return params


def apply_freeze_policy(
    matcher: ConditionalFlowMatcher,
    assembler: ConditioningAssembler | None,
    policy: str = "none",
) -> list[torch.nn.Parameter]:
    """Freeze part of the model for a fine-tuning stage.

    ``none`` is the project default, for fine-tuning included: KOLF2.1J is z-scored against
    same-batch NTCs while the pretraining lines are log1p counts, so the latent geometry the
    field transports through moves between the stages. Freezing the conditioning encoders would
    leave them describing genes in the pretraining geometry while the field is asked to transport
    in the new one. A low learning rate over all the weights adapts both together, and is cheap
    here because the fine-tuning set is one line. ``conditioning`` is kept as the ablation arm
    that answers whether that mattered.

    Args:
        matcher: The flow matching module.
        assembler: The conditioning assembler, whose sources may hold parameters.
        policy: ``"none"`` (train everything), ``"conditioning"`` (freeze the layer tokenizer and
            any parameterised conditioning source, so only the velocity field adapts), or
            ``"field"`` (the mirror image, for diagnosing which half moved).

    Returns:
        The parameters that were frozen, in case the caller wants to assert on them.
    """
    if policy not in FREEZE_POLICIES:
        raise ValueError(f"unknown freeze policy {policy!r}; expected one of {FREEZE_POLICIES}")

    for param in matcher.parameters():
        param.requires_grad_(True)
    for source in getattr(assembler, "sources", []) or []:
        for param in _module_parameters(source):
            param.requires_grad_(True)

    if policy == "none":
        return []

    cond_params = conditioning_parameters(matcher, assembler)
    if policy == "conditioning":
        frozen = cond_params
    else:
        cond_ids = {id(p) for p in cond_params}
        frozen = [p for p in matcher.parameters() if id(p) not in cond_ids]

    for param in frozen:
        param.requires_grad_(False)
    logger.info("freeze policy %s: %d parameter tensors frozen", policy, len(frozen))
    return frozen


def balance_weights(cell_lines: list[str], device: torch.device | str) -> torch.Tensor:
    """Per-sample weights that equalise the cell lines present in a batch.

    The lines differ eightfold in perturbation count (HepG2 at 255 against K562 at 2,161), so an
    unweighted batch is mostly K562 and the field is fitted to K562. Weighting each row by the
    reciprocal of its line's count in the batch makes every line contribute equally regardless of
    how many rows it won, which is the thing the sampler cannot fix on its own.
    """
    counts: dict[str, int] = {}
    for line in cell_lines:
        counts[line] = counts.get(line, 0) + 1
    return torch.tensor(
        [1.0 / counts[line] for line in cell_lines], dtype=torch.float32, device=device
    )


def cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int | None,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Linear warmup, then cosine decay to ``min_lr_ratio`` of the peak.

    ``total_steps`` of ``None`` holds the peak rate after warmup instead of decaying. That is the
    honest behaviour when the number of steps is not known ahead of time — a cosine over a guessed
    horizon decays on a schedule unrelated to the run that actually happens.
    """

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        if total_steps is None:
            return 1.0
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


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
        balance_cell_lines: Weight each batch so the lines contribute equally; see
            :func:`balance_weights`.
        monitor: Which key of :meth:`validate`'s output selects the best checkpoint. The default
            is the population energy distance rather than ``flow_loss``, because the regression
            loss can fall while the transported population drifts.
        min_delta: Improvement below this does not count, for early stopping or for ``best.pt``.
        checkpoint_every_steps: Also write ``last.pt`` this often inside an epoch; ``None``
            writes only at epoch boundaries. On an epoch measured in hours, that is the
            difference between losing minutes and losing hours to a wall-time kill.
        sampling: Keyword arguments for the :class:`~geneflow.models.sampler.FlowSampler` built
            for validation, e.g. ``{"n_steps": 50, "method": "midpoint"}``.
        max_val_experiments: Cap on how many held-out experiments the population distance is
            averaged over per validation pass. Integration over every experiment of a 2.5M-cell
            atlas would cost more than the epoch that preceded it.
        config: The resolved config this trainer came from, stored in the checkpoint so a
            checkpoint says what produced it.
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
        balance_cell_lines: bool = True,
        monitor: str = "energy_distance",
        min_delta: float = 0.0,
        checkpoint_every_steps: int | None = 1000,
        sampling: Mapping[str, Any] | None = None,
        max_val_experiments: int | None = 64,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.matcher = matcher.to(device)
        self.assembler = assembler
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.grad_clip = grad_clip
        self.checkpoint_dir = Path(checkpoint_dir)
        self.balance_cell_lines = balance_cell_lines
        self.monitor = monitor
        self.min_delta = float(min_delta)
        self.checkpoint_every_steps = checkpoint_every_steps
        self.sampling = dict(sampling or {})
        self.max_val_experiments = max_val_experiments
        self.config = dict(config or {})
        self.state = TrainerState()

    # ------------------------------------------------------------------ paths

    @property
    def last_path(self) -> Path:
        return self.checkpoint_dir / "last.pt"

    @property
    def best_path(self) -> Path:
        return self.checkpoint_dir / "best.pt"

    # ----------------------------------------------------------- conditioning

    @property
    def uses_tokens(self) -> bool:
        """Whether the field reads per-layer tokens rather than one flat vector."""
        return isinstance(self.matcher.field, CrossAttentionVelocityField) or hasattr(
            self.matcher.field, "tokenize"
        )

    def build_conditioning(
        self, cell_lines: list[str], target_genes: list[str]
    ) -> ConditioningBatch:
        """Assemble the conditioning for one batch, in the shape this field takes.

        The cross-attention field gets the blocks kept apart and tokenized, because that is what
        makes a layer ablation a masking operation instead of an architecture change. The FiLM
        baseline gets the flat vector.
        """
        if self.uses_tokens:
            blocks, coverage = self.assembler.assemble_blocks(
                cell_lines, target_genes, device=self.device
            )
            tokens = self.matcher.field.tokenize(blocks, coverage)
            return ConditioningBatch(cond=tokens, tokens=tokens)
        vector = self.assembler.assemble(cell_lines, target_genes, device=self.device)
        # Unwrapped by type, not by attribute: a torch.Tensor has both a `.values` (a method) and
        # a `.layout` (its memory layout), so duck typing picks the wrong branch either way.
        values = vector.values if isinstance(vector, ConditioningVector) else vector
        return ConditioningBatch(cond=values, tokens=None)

    # -------------------------------------------------------------- one step

    def train_step(self, batch: object) -> dict[str, float]:
        """One optimizer step. Returns the metrics to log."""
        self.matcher.train()
        z_0, z_1, cell_lines, target_genes = _unpack(batch, self.device)

        cond = self.build_conditioning(cell_lines, target_genes)
        weights = (
            balance_weights(cell_lines, self.device) if self.balance_cell_lines else None
        )
        output = self.matcher(z_0, z_1, cond.cond, weights=weights)

        self.optimizer.zero_grad(set_to_none=True)
        output.loss.backward()
        grad_norm = float("nan")
        if self.grad_clip is not None:
            trainable = [p for p in self.matcher.parameters() if p.requires_grad]
            if trainable:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(trainable, self.grad_clip)
                )
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        self.state.step += 1

        return {
            "loss": float(output.loss.detach()),
            "grad_norm": grad_norm,
            "lr": float(self.optimizer.param_groups[0]["lr"]),
        }

    # -------------------------------------------------------------- validate

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> dict[str, float]:
        """Evaluate on the validation lines.

        Reports the flow matching loss and the population MMD between predicted and observed
        perturbed cells, per held-out line, with the energy distance alongside.

        ``discrimination`` is computed on the **latent** effect vectors, not in gene space, so it
        is a proxy for the reported figure rather than the figure itself. Selecting on it is sound
        only while it tracks the gene-space number, which must be measured per basis and never
        assumed: the reported metric uses the Manhattan distance, and an L1 ranking is not
        preserved by a linear projection, even an orthonormal one.
        ``scripts/selection_proxy.py`` measures that agreement. Do not trust the proxy on a basis
        it has not been checked against.

        Whatever it is computed on, selection must run on the **validation** perturbations. The
        moment a metric selects on the reported held-out set, the reported number stops being held
        out at all.

        Do not select on ``energy_distance`` or ``mmd``. Both are unnormalised distances between a
        predicted and an observed population, and a model that barely moves the cells scores well
        on them: predicting close to control costs less than moving in a partly wrong direction.
        Measured over 1, 2 and 3 training donors, both rose monotonically while ``flow_loss`` on
        the same held-out line fell, so selecting on them picked the epoch-0 checkpoint every
        time. ``flow_loss`` is the objective, is held out, and is what ``monitor`` should name;
        the population distances are worth reporting and worth watching, but not optimising.

        Returns:
            ``{"flow_loss": ..., "energy_distance": ..., "mmd": ..., "discrimination": ...,
            "n_experiments": ...}``,
            plus ``energy_distance/<line>`` per validation line. The per-experiment distances are
            averaged within a line first and the lines averaged after, so one line with many
            perturbations does not decide the metric on its own.
        """
        self.matcher.eval()
        sampler = FlowSampler(self.matcher.field, **self.sampling)

        losses: list[float] = []
        per_line: dict[str, list[float]] = {}
        effects: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        mmds: list[float] = []
        n_experiments = 0
        budget = self.max_val_experiments

        for batch in loader:
            z_0, z_1, cell_lines, target_genes = _unpack(batch, self.device)
            cond = self.build_conditioning(cell_lines, target_genes)
            output = self.matcher(z_0, z_1, cond.cond, weights=None)
            losses.append(float(output.loss))

            experiments = _group_by_experiment(cell_lines, target_genes)
            for (line, _gene), rows in experiments.items():
                if budget is not None and n_experiments >= budget:
                    break
                if len(rows) < 2:
                    # The within-population terms are meaningless for a single cell, and a
                    # one-cell "population" distance is noise the selection would follow.
                    continue
                index = torch.as_tensor(rows, device=z_0.device)
                predicted = sampler.sample(
                    z_0[index], _select_cond(cond.cond, index)
                )
                observed = z_1[index]
                per_line.setdefault(line, []).append(
                    float(energy_distance(predicted, observed))
                )
                mmds.append(float(population_mmd(predicted, observed)))
                # Effect vectors, for discrimination. The control mean is subtracted from both
                # sides so the metric sees what the perturbation *changed*, which is what the
                # reported discrimination compares; a shared stress response cancels out.
                control_mean = z_0[index].mean(dim=0)
                effects.setdefault(line, {})[_gene] = (
                    (predicted.mean(dim=0) - control_mean).detach().cpu().numpy(),
                    (observed.mean(dim=0) - control_mean).detach().cpu().numpy(),
                )
                n_experiments += 1

        metrics: dict[str, float] = {
            "flow_loss": float(np.mean(losses)) if losses else float("nan"),
            "n_experiments": float(n_experiments),
        }
        for line, values in sorted(per_line.items()):
            metrics[f"energy_distance/{line}"] = float(np.mean(values))
        line_means = [np.mean(values) for values in per_line.values()]
        metrics["energy_distance"] = float(np.mean(line_means)) if line_means else float("nan")
        metrics["mmd"] = float(np.mean(mmds)) if mmds else float("nan")

        # Discrimination, per line then averaged, over however many perturbations the budget let
        # through. A line with one perturbation is skipped rather than scored: there is nothing to
        # be specific *against*, and `perturbation_discrimination` would raise.
        scores: list[float] = []
        for line, by_gene in sorted(effects.items()):
            if len(by_gene) < 2:
                continue
            score = perturbation_discrimination_score(
                {gene: pair[0] for gene, pair in by_gene.items()},
                {gene: pair[1] for gene, pair in by_gene.items()},
            )
            metrics[f"pert_discrimination/{line}"] = float(score)
            scores.append(float(score))
        # Oriented higher-is-better, like every reported metric. The training log and the scorer
        # have to agree about direction; a validation curve that fell while the scorer's number
        # rose would be read as a model getting worse while improving.
        metrics["pert_discrimination"] = float(np.mean(scores)) if scores else float("nan")
        metrics["n_discriminated"] = float(sum(len(v) for v in effects.values() if len(v) > 1))
        return metrics

    # ------------------------------------------------------------------- fit

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        max_epochs: int,
        patience: int | None = None,
    ) -> TrainerState:
        """Run training to ``max_epochs``, with optional early stopping on the validation metric.

        Picks up from whatever :attr:`state` holds, so calling this after :meth:`load_checkpoint`
        continues a killed run rather than restarting it. Returns the final state.
        """
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if self.state.stopped_early:
            logger.info("run already stopped early at epoch %d; nothing to do", self.state.epoch)
            return self.state

        start_epoch = self.state.epoch
        for epoch in range(start_epoch, max_epochs):
            self.state.epoch = epoch
            train_metrics = self._run_epoch(train_loader)

            val_metrics = self.validate(val_loader)
            record = {
                "epoch": float(epoch),
                "step": float(self.state.step),
                **{f"train/{k}": v for k, v in train_metrics.items()},
                **{f"val/{k}": v for k, v in val_metrics.items()},
            }
            self.state.history.append(record)
            logger.info(
                "epoch %d step %d | train loss %.5f | val %s %.5f",
                epoch,
                self.state.step,
                train_metrics.get("loss", float("nan")),
                self.monitor,
                val_metrics.get(self.monitor, float("nan")),
            )

            current = val_metrics.get(self.monitor)
            improved = (
                current is not None
                and not math.isnan(current)
                and current < self.state.best_metric - self.min_delta
            )
            if improved:
                self.state.best_metric = float(current)
                self.state.best_step = self.state.step
                self.state.epochs_without_improvement = 0
            else:
                self.state.epochs_without_improvement += 1

            # The epoch counter is advanced before writing, so a resumed run starts on the next
            # epoch rather than repeating the one that has just been validated.
            self.state.epoch = epoch + 1
            self.save_checkpoint(self.last_path, is_best=False)
            if improved:
                self.save_checkpoint(self.best_path, is_best=True)

            if patience is not None and self.state.epochs_without_improvement >= patience:
                logger.info(
                    "early stop at epoch %d: no improvement in %s for %d epochs (best %.5f at "
                    "step %d)",
                    epoch,
                    self.monitor,
                    self.state.epochs_without_improvement,
                    self.state.best_metric,
                    self.state.best_step,
                )
                self.state.stopped_early = True
                self.save_checkpoint(self.last_path, is_best=False)
                break

        return self.state

    def _run_epoch(self, loader: Iterable[object]) -> dict[str, float]:
        """One pass over the training loader, returning the mean of the step metrics."""
        totals: dict[str, float] = {}
        n_batches = 0
        for batch in loader:
            metrics = self.train_step(batch)
            for key, value in metrics.items():
                if not math.isnan(value):
                    totals[key] = totals.get(key, 0.0) + value
            n_batches += 1
            if (
                self.checkpoint_every_steps
                and self.state.step % self.checkpoint_every_steps == 0
            ):
                # Mid-epoch insurance against the wall-time kill. The resumed run replays this
                # epoch from its start; what is bought is the epochs before it, not this one.
                self.save_checkpoint(self.last_path, is_best=False)
        if n_batches == 0:
            raise ValueError("the training loader yielded no batches")
        return {key: value / n_batches for key, value in totals.items()}

    # ------------------------------------------------------------ checkpoints

    def save_checkpoint(self, path: str | Path, is_best: bool = False) -> None:
        """Write weights, optimizer state and :class:`TrainerState`.

        Also the scheduler and the RNG streams, because a resume that restores the weights but
        not the schedule silently trains the rest of the run at the wrong learning rate.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "format": CHECKPOINT_FORMAT,
            "model": self.matcher.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "state": asdict(self.state),
            "is_best": is_best,
            "config": self.config,
            # The conditioning's fitted state, because the weights were trained against this
            # token layout and this standardisation. A checkpoint without it can only be
            # evaluated by refitting on the exact training contexts, rereading them off disk.
            "conditioning": (
                self.assembler.state_dict()
                if getattr(self, "assembler", None) is not None
                and hasattr(self.assembler, "state_dict")
                else None
            ),
            "rng": {
                "torch": torch.get_rng_state(),
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
        }
        # Written beside the target and moved into place, so a kill during the write leaves the
        # previous checkpoint intact instead of a truncated one.
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)
        logger.debug("wrote %s (step %d)", path, self.state.step)

    def load_checkpoint(
        self,
        path: str | Path,
        load_optimizer: bool = True,
        load_state: bool = True,
        load_rng: bool = True,
        load_conditioning: bool = True,
        strict: bool = True,
    ) -> TrainerState:
        """Restore a checkpoint written by :meth:`save_checkpoint`.

        Args:
            path: The checkpoint file.
            load_optimizer: Also restore the optimizer and scheduler. A fine-tuning stage sets
                this to False: it wants the pretrained weights with a fresh low-LR optimizer, not
                the pretraining Adam moments and a schedule that has already decayed.
            load_conditioning: Also restore the conditioning fitted when this checkpoint was
                written. True for a resume and for evaluation, where the saved conditioning is the
                one the weights were trained against. **False when starting a new stage on old
                weights**: that stage has already fitted its own conditioning over its own
                contexts, and overwriting it with stage one's leaves the new context with no
                summary at all — ``CellEmbeddingContext.embed`` zero-fills an unknown line and
                ``covers`` reports it absent, so the token is masked on every row. That is exactly
                what happened to the KOLF2.1J fine-tune of 2026-12-27: it fitted a summary for
                KOLF2.1J at 04:04:42, loaded stage one's three public lines over it at 04:04:47,
                and trained and scored with its only cell-context token blank.
            load_state: Also restore :class:`TrainerState`. False starts the step and epoch
                counters from zero, which is what a new stage wants.
            load_rng: Restore the RNG streams, so a resumed run draws the same pairings it would
                have drawn.
            strict: Passed to ``load_state_dict`` for the model.

        Returns:
            The restored (or freshly zeroed) :class:`TrainerState`.
        """
        path = Path(path)
        payload = torch.load(path, map_location=self.device, weights_only=False)
        version = payload.get("format")
        if version != CHECKPOINT_FORMAT:
            raise ValueError(
                f"{path} is checkpoint format {version!r}, this code writes {CHECKPOINT_FORMAT}"
            )
        self.matcher.load_state_dict(payload["model"], strict=strict)
        saved_conditioning = payload.get("conditioning")
        has_assembler = getattr(self, "assembler", None) is not None
        if load_conditioning and saved_conditioning and has_assembler:
            self.assembler.load_state_dict(saved_conditioning)
        if load_optimizer:
            self.optimizer.load_state_dict(payload["optimizer"])
            if self.scheduler is not None and payload.get("scheduler") is not None:
                self.scheduler.load_state_dict(payload["scheduler"])
        if load_state:
            self.state = TrainerState(**payload["state"])
        else:
            self.state = TrainerState()
        if load_rng and payload.get("rng"):
            rng = payload["rng"]
            torch_state = rng["torch"]
            torch.set_rng_state(
                torch_state.cpu() if hasattr(torch_state, "cpu") else torch_state
            )
            np.random.set_state(rng["numpy"])
            random.setstate(_as_rng_tuple(rng["python"]))
        # Reported from the file, not from ``self.state``: a stage that passes load_state=False
        # has just zeroed the counters, and logging those would read as though untrained weights
        # had been loaded.
        written = payload["state"]
        logger.info(
            "loaded %s (written at step %d, epoch %d, best %s %.5f; counters %s)",
            path,
            written["step"],
            written["epoch"],
            self.monitor,
            written["best_metric"],
            "restored" if load_state else "reset for a new stage",
        )
        return self.state

    # ----------------------------------------------------------- construction

    @classmethod
    def from_config(
        cls,
        cfg: Config,
        assembler: ConditioningAssembler | None = None,
        total_steps: int | None = None,
        checkpoint_dir: str | Path | None = None,
        device: str | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> Trainer:
        """Build a trainer, its model and its conditioning from a config.

        Args:
            cfg: The resolved config.
            assembler: A pre-built assembler. Passed in by the staging code, which has already
                fitted the sources on the training keys; built from ``cfg`` when omitted.
            total_steps: Horizon for the cosine schedule. ``None`` holds the peak LR after
                warmup rather than decaying on a guessed horizon.
            checkpoint_dir: Overrides ``train.checkpoint_dir``.
            device: Overrides ``train.device``.
            overrides: Extra ``train`` keys, applied last. This is how a stage sets its own
                learning rate without a second config layer.
        """
        train_cfg = dict(cfg.get("train", {}))
        train_cfg.update(dict(overrides or {}))
        model_cfg = dict(cfg.get("model", {}))

        resolved_device = device or train_cfg.get("device", "cuda")
        if resolved_device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("train.device=%s but no CUDA here; falling back to cpu", resolved_device)
            resolved_device = "cpu"

        if assembler is None:
            assembler = build_assembler(cfg)

        field = build_velocity_field(cfg, assembler)
        flow_cfg = dict(model_cfg.get("flow", {}))
        matcher = ConditionalFlowMatcher(
            field,
            sigma=float(flow_cfg.get("sigma", 0.0)),
            coupling=str(flow_cfg.get("coupling", "independent")),
            time_sampler=str(flow_cfg.get("time_sampler", "uniform")),
        )

        apply_freeze_policy(matcher, assembler, str(train_cfg.get("freeze", "none")))

        params = [p for p in matcher.parameters() if p.requires_grad]
        for source in getattr(assembler, "sources", []) or []:
            params.extend(p for p in _module_parameters(source) if p.requires_grad)
        optimizer = build_optimizer(params, train_cfg)
        scheduler = build_scheduler(optimizer, train_cfg, total_steps)

        return cls(
            matcher=matcher,
            assembler=assembler,
            optimizer=optimizer,
            scheduler=scheduler,
            device=resolved_device,
            grad_clip=train_cfg.get("grad_clip", 1.0),
            checkpoint_dir=checkpoint_dir or train_cfg.get("checkpoint_dir", "checkpoints"),
            balance_cell_lines=bool(train_cfg.get("balance_cell_lines", True)),
            monitor=str(train_cfg.get("monitor", "energy_distance")),
            min_delta=float(train_cfg.get("min_delta", 0.0)),
            checkpoint_every_steps=train_cfg.get("checkpoint_every_steps", 1000),
            sampling=dict(model_cfg.get("sampling", {})),
            max_val_experiments=train_cfg.get("max_val_experiments", 64),
            config=dict(cfg),
        )


# --------------------------------------------------------------------- builders


def build_optimizer(
    params: Iterable[torch.nn.Parameter], train_cfg: Mapping[str, Any]
) -> torch.optim.Optimizer:
    """AdamW by default: the field is a residual MLP stack with LayerNorm, where decoupled weight
    decay is the setting that behaves as the config says it does."""
    params = list(params)
    if not params:
        raise ValueError("no trainable parameters; check train.freeze")
    kind = str(train_cfg.get("optimizer", "adamw")).lower()
    lr = float(train_cfg.get("lr", 1.0e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1.0e-4))
    betas = tuple(train_cfg.get("betas", (0.9, 0.999)))  # type: ignore[arg-type]
    if kind == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas)
    if kind == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay, betas=betas)
    if kind == "sgd":
        return torch.optim.SGD(
            params, lr=lr, weight_decay=weight_decay, momentum=float(train_cfg.get("momentum", 0.9))
        )
    raise ValueError(f"unknown optimizer {kind!r}; expected adamw, adam or sgd")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    train_cfg: Mapping[str, Any],
    total_steps: int | None = None,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Build the LR schedule named by ``train.scheduler``."""
    kind = train_cfg.get("scheduler", "cosine")
    if kind in (None, "none", "constant"):
        return None
    warmup = int(train_cfg.get("warmup_steps", 0))
    if kind == "cosine":
        return cosine_schedule_with_warmup(
            optimizer,
            warmup_steps=warmup,
            total_steps=total_steps or train_cfg.get("total_steps"),
            min_lr_ratio=float(train_cfg.get("min_lr_ratio", 0.05)),
        )
    if kind == "linear":
        horizon = total_steps or train_cfg.get("total_steps")

        def lr_lambda(step: int) -> float:
            if warmup > 0 and step < warmup:
                return (step + 1) / warmup
            if horizon is None:
                return 1.0
            remaining = (horizon - step) / max(1, horizon - warmup)
            return max(0.0, min(1.0, remaining))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    raise ValueError(f"unknown scheduler {kind!r}; expected cosine, linear or none")


def resolve_latent_dim(cfg: Mapping[str, Any]) -> int:
    """Latent width of the configured latent space.

    Read from the space that is actually selected, not from a top-level ``latent_dim``: the three
    spaces are meant to be compared, and a PCA run that quietly used the foundation model's 1,280
    would compare nothing.
    """
    space = cfg.get("model", {}).get("latent_space", {})
    kind = space.get("kind", "pca")
    block = space.get(kind, {})
    dim = block.get("latent_dim")
    if dim is None:
        raise KeyError(f"model.latent_space.{kind}.latent_dim is not set")
    return int(dim)


def build_assembler(
    cfg: Mapping[str, Any], layers: list[str] | None = None
) -> ConditioningAssembler:
    """Construct the conditioning assembler named by ``cfg['conditioning']``.

    Only the enabled sources are built, and ``layers`` narrows that further — which is how the
    ablation sweep and the two-stage configs select a subset without editing the config tree.
    Building a source does not load its asset; the staging code fits the assembler on the
    training keys once the populations are in hand.
    """
    from geneflow.conditioning.cell_context import CellEmbeddingContext, TFActivityContext
    from geneflow.conditioning.gene_knowledge import (
        DepMapCoDependency,
        ESMCSequence,
        GOTerms,
        SPACEEmbedding,
    )

    cond_cfg = cfg.get("conditioning", {})
    sources_cfg = dict(cond_cfg.get("sources", {}))
    wanted = set(layers) if layers is not None else None

    sources: list[Any] = []
    for name, block in sources_cfg.items():
        block = dict(block or {})
        if not block.get("enabled", False):
            continue
        if wanted is not None and name not in wanted:
            continue
        if name == "cell_embedding":
            sources.append(
                CellEmbeddingContext(include_dispersion=bool(block.get("include_dispersion", True)))
            )
        elif name == "tf_activity":
            sources.append(TFActivityContext(method=str(block.get("method", "ulm"))))
        elif name == "space":
            # aliases and gene_names are forwarded, not dropped: the released vectors may be
            # keyed by STRING protein id rather than symbol, in which case the alias table is the
            # only thing that makes the layer usable, and gene_names restricts the embedding to
            # the project's own gene space.
            sources.append(
                SPACEEmbedding(
                    embeddings=block.get("embeddings"),
                    dim=int(block.get("dim", 128)),
                    aliases=block.get("aliases"),
                    gene_names=block.get("gene_names"),
                )
            )
        elif name == "go":
            sources.append(
                GOTerms(
                    namespaces=tuple(block.get("namespaces", ("biological_process",))),
                    min_genes=int(block.get("min_genes", 10)),
                    dim=int(block.get("dim", 64)),
                )
            )
        elif name == "depmap":
            sources.append(
                DepMapCoDependency(
                    gene_effect=block.get("gene_effect"), dim=int(block.get("dim", 64))
                )
            )
        elif name == "esmc":
            sources.append(
                ESMCSequence(embeddings=block.get("embeddings"), dim=int(block.get("dim", 960)))
            )
        elif name == "gnn":
            # GeneGraphEncoder is an nn.Module over a loaded GeneGraph, not a ConditioningSource:
            # it has embed_genes, not embed/covers/key_kind. The adapter between the two belongs
            # in the conditioning package next to the other sources, and does not exist yet.
            # Raising names the missing piece instead of silently dropping the layer, which would
            # make a "with GNN" ablation arm that quietly ran without it.
            raise NotImplementedError(
                "conditioning source 'gnn' needs a ConditioningSource adapter around "
                "geneflow.models.gnn.GeneGraphEncoder (and a loaded STRING graph). The first "
                "conditioning configuration uses the frozen 'space' embeddings instead; enable "
                "gnn once the adapter lands in geneflow.conditioning."
            )
        elif name == "paper":
            from geneflow.conditioning.literature import PaperContext

            sources.append(PaperContext.from_config(block).build())
        else:
            raise KeyError(f"unknown conditioning source {name!r}")

    if not sources:
        raise ValueError(
            "no conditioning sources enabled; the field has nothing to distinguish one "
            "perturbation from another"
        )
    return ConditioningAssembler(
        sources,
        append_coverage=bool(cond_cfg.get("append_coverage", True)),
        standardise=bool(cond_cfg.get("standardise", True)),
    )


def build_velocity_field(
    cfg: Mapping[str, Any], assembler: ConditioningAssembler
) -> VelocityField | CrossAttentionVelocityField:
    """Build the velocity field named by ``model.velocity_field.conditioning``."""
    field_cfg = dict(cfg.get("model", {}).get("velocity_field", {}))
    kind = str(field_cfg.get("conditioning", "cross_attention"))
    latent_dim = resolve_latent_dim(cfg)

    # A source whose width is still zero has not been fitted yet — CellEmbeddingContext learns its
    # width from the control latents it summarises. Building the field anyway gives a tokenizer
    # with a zero-element projection, which trains without complaint and conditions on nothing.
    empty = sorted(name for name, dim in assembler.layer_dims().items() if dim <= 0)
    if empty:
        raise ValueError(
            f"conditioning layer(s) {empty} have width 0: fit the assembler on the training "
            "cell lines and target genes before building the field (CellEmbeddingContext.fit "
            "sets its width from the control latents), then pass it to Trainer.from_config"
        )

    common = {
        "latent_dim": latent_dim,
        "width": int(field_cfg.get("width", 1024)),
        "depth": int(field_cfg.get("depth", 6)),
        "time_dim": int(field_cfg.get("time_dim", 128)),
        "dropout": float(field_cfg.get("dropout", 0.0)),
        "condition_on_source": bool(field_cfg.get("condition_on_source", True)),
    }
    if kind == "cross_attention":
        return CrossAttentionVelocityField(
            layer_dims=assembler.layer_dims(),
            token_dim=int(field_cfg.get("token_dim", 256)),
            n_heads=int(field_cfg.get("n_heads", 8)),
            **common,
        )
    if kind == "film":
        return VelocityField(cond_dim=assembler.dim, **common)
    raise ValueError(
        f"unknown velocity field conditioning {kind!r}; expected cross_attention or film"
    )


# ----------------------------------------------------------------------- helpers


def _unpack(
    batch: object, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor, list[str], list[str]]:
    """Pull ``(z_control, z_perturbed, cell_line, target_gene)`` out of a batch.

    Accepts a :class:`~geneflow.data.datasets.PerturbationBatch` or any mapping carrying the same
    four keys, so the loop does not depend on the data layer's class identity.
    """
    if isinstance(batch, Mapping):
        z_0 = batch["z_control"]
        z_1 = batch["z_perturbed"]
        cell_line = batch["cell_line"]
        target_gene = batch["target_gene"]
    else:
        try:
            z_0 = batch.z_control
            z_1 = batch.z_perturbed
            cell_line = batch.cell_line
            target_gene = batch.target_gene
        except AttributeError as exc:  # pragma: no cover - defensive
            raise TypeError(
                "batch must be a PerturbationBatch or a mapping with z_control, z_perturbed, "
                f"cell_line and target_gene; got {type(batch).__name__}"
            ) from exc
    z_0 = torch.as_tensor(z_0, dtype=torch.float32).to(device)
    z_1 = torch.as_tensor(z_1, dtype=torch.float32).to(device)
    return z_0, z_1, list(cell_line), list(target_gene)


def _group_by_experiment(
    cell_lines: list[str], target_genes: list[str]
) -> dict[tuple[str, str], list[int]]:
    """Row indices per ``(cell line, target gene)``, which is the unit a population distance is
    defined on: comparing a batch's cells to a batch's cells across experiments would measure
    nothing about any one perturbation."""
    groups: dict[tuple[str, str], list[int]] = {}
    for row, (line, gene) in enumerate(zip(cell_lines, target_genes, strict=True)):
        groups.setdefault((line, gene), []).append(row)
    return groups


def _select_cond(cond: Any, index: torch.Tensor) -> Any:
    """Take the conditioning rows of one experiment.

    Typed rather than duck-typed for the same reason as ``build_conditioning``: a torch.Tensor
    carries a ``.names`` of its own (named tensors), so attribute probing is not a safe test here.
    """
    if isinstance(cond, ConditioningTokens):
        return ConditioningTokens(
            values=cond.values[index], mask=cond.mask[index], names=list(cond.names)
        )
    return cond[index]


def _as_rng_tuple(state: Any) -> tuple[Any, ...]:
    """``random.setstate`` insists on a tuple; ``torch.load`` may hand back a list."""
    if isinstance(state, tuple):
        version, internal, gauss = state
    else:
        version, internal, gauss = state[0], state[1], state[2]
    return (version, tuple(internal), gauss)


__all__ = [
    "Trainer",
    "TrainerState",
    "ConditioningBatch",
    "apply_freeze_policy",
    "balance_weights",
    "build_assembler",
    "build_optimizer",
    "build_scheduler",
    "build_velocity_field",
    "conditioning_parameters",
    "cosine_schedule_with_warmup",
    "resolve_latent_dim",
    "FREEZE_POLICIES",
    "CHECKPOINT_FORMAT",
]
