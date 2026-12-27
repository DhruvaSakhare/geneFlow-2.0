"""The two-stage training regime: pretrain on the public lines, fine-tune on KOLF2.1J.

The owner's words: *"train on different datasets and then for the KOLF2.1J atlas i want to fine
tune on some perturbations and then predict for the rest"*. That is two stages, run one after the
other, not one joint fit:

1. :func:`pretrain` — the seven public CRISPRi lines, log1p counts, split leave-one-line-out, so
   model selection measures transfer to an unseen *context*.
2. :func:`finetune` — KOLF2.1J, a single iPSC line z-scored against same-batch NTCs, split on
   *perturbations*. The stage starts from the pretrained weights and continues at a low learning
   rate over a subset of the atlas's perturbations; the rest are predicted and never touched by a
   gradient.

**Why this path does not need ``train.allow_mixed_units``.** The seven lines are log1p counts and
the atlas is z-scored against its own NTCs. Merging them into one training set claims they are one
distribution, and :func:`geneflow.data.multi.check_units` rightly refuses that without
``train.allow_mixed_units``. Here they never meet: each stage builds its loaders from one unit
family only, there is no gradient step in which a log1p cell and a z-scored cell both appear, and
so nothing has to be waived. :func:`stage_units` enforces that per stage rather than trusting the
config — if a stage's own dataset list is mixed, the stage fails, and it fails without an escape
hatch, because within a single stage mixing really would be the error the check exists to catch.
The joint-training path in :mod:`geneflow.data.multi` is untouched and still requires the flag.

What the stages carry across is weights, not optimizer state: a fine-tune resets the step counter,
the Adam moments and the schedule, since the pretraining schedule has already decayed and its
moments describe a different objective.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from geneflow.training.trainer import Trainer, TrainerState, build_assembler
from geneflow.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from torch.utils.data import DataLoader

    from geneflow.conditioning.assembler import ConditioningAssembler
    from geneflow.utils.config import Config

logger = get_logger(__name__)

#: Stage names, which are also the config sections and the CLI subcommands.
STAGES = ("pretrain", "finetune")

#: Builds ``{"train": DataLoader, "val": DataLoader, ...}`` for one stage. Injected so the staging
#: code does not read data files itself and so the tests can run on synthetic populations.
LoaderFactory = Callable[[Any, str], Mapping[str, "DataLoader"]]


@dataclass
class StageResult:
    """What one stage produced.

    Attributes:
        stage: ``"pretrain"`` or ``"finetune"``.
        checkpoint_dir: Where this stage's checkpoints went.
        last_checkpoint: The ``last.pt`` written at the end, for resuming.
        best_checkpoint: The ``best.pt`` selected on the monitored metric, or ``None`` if the
            metric never improved (a run that was killed inside its first epoch).
        state: The trainer state at the end of the stage.
        metrics: The last validation metrics of the stage.
        units: The unit family this stage trained in, as :func:`stage_units` resolved it.
    """

    stage: str
    checkpoint_dir: Path
    last_checkpoint: Path
    best_checkpoint: Path | None
    state: TrainerState
    metrics: dict[str, float] = field(default_factory=dict)
    units: str | None = None

    @property
    def resume_from(self) -> Path:
        """Which checkpoint the next stage should start from: the selected one if there is one."""
        return self.best_checkpoint or self.last_checkpoint


class MixedUnitsInStageError(ValueError):
    """A single stage was handed datasets in different units.

    Deliberately not waivable. Across stages, mixing is fine because the stages are sequential;
    inside one stage it is the error :func:`geneflow.data.multi.check_units` exists to catch.
    """


def stage_config(cfg: Mapping[str, Any], stage: str) -> dict[str, Any]:
    """The ``train`` overrides for one stage.

    A stage reads ``stages.<stage>`` and falls back to ``train`` for anything it does not set, so
    the two stages share one config file and differ only where they must — chiefly the learning
    rate and the split.
    """
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
    return dict(cfg.get("stages", {}).get(stage, {}) or {})


def stage_datasets(cfg: Mapping[str, Any], stage: str) -> list[str]:
    """Dataset names this stage trains on, from ``stages.<stage>.datasets``."""
    return list(stage_config(cfg, stage).get("datasets", []) or [])


def stage_units(cfg: Mapping[str, Any], stage: str) -> str | None:
    """Resolve, and insist on, one unit family for this stage's datasets.

    Returns ``None`` when the stage names no datasets (the synthetic path in the tests, and any
    run whose loaders are injected), which is the only case where there is nothing to check.

    Raises:
        MixedUnitsInStageError: If the stage's own datasets disagree on units. There is no
            ``allow_mixed`` here on purpose: see this module's docstring.
    """
    names = stage_datasets(cfg, stage)
    if not names:
        return None
    # Imported lazily: the staging code must not drag the data layer in at import time, and this
    # is the one place it needs it.
    from geneflow.data.multi import check_units
    from geneflow.data.registry import specs_from_config

    specs = [spec for spec in specs_from_config(cfg) if spec.name in set(names)]
    missing = sorted(set(names) - {spec.name for spec in specs})
    if missing:
        raise KeyError(f"stage {stage!r} names datasets with no spec: {missing}")
    try:
        return check_units(specs, allow_mixed=False)
    except Exception as exc:  # noqa: BLE001 - re-raised as the stage-level error
        raise MixedUnitsInStageError(
            f"stage {stage!r} mixes units across {sorted(names)}: {exc}. Stages are sequential, "
            "so put the differently normalised datasets in different stages rather than setting "
            "train.allow_mixed_units."
        ) from exc


def _perturbation_list(settings: Mapping[str, Any], key: str) -> list[str]:
    """A stage's gene list, given inline or as a path to a file holding one.

    The real lists are too long for a config to carry honestly — 1,823 usable KOLF2.1J
    perturbations and 303 novel ones — and they are *derived*, by ``scripts/deg_filter.py``
    against a null-calibrated effect floor, so pasting them into YAML would fork the record. A
    string value is read as a path instead:

    * ``.json`` — either a list of names, or an object with the key under ``key`` or under
      ``genes``/``perturbations``. ``kolf_usable_perturbations.json`` is this shape.
    * anything else — one name per line, ``#`` comments and blanks skipped.

    Raises:
        FileNotFoundError: The path does not exist. Not a warning: a missing list would fall back
            to the random split and report it under the held-out-by-name heading.
    """
    value = settings.get(key)
    if value is None or value == []:
        return []
    if not isinstance(value, str):
        return [str(gene) for gene in value]

    path = Path(value)
    if not path.exists():
        raise FileNotFoundError(f"stages.*.{key} points at {path}, which does not exist")
    if path.suffix == ".json":
        loaded = json.loads(path.read_text())
        if isinstance(loaded, dict):
            for candidate in (key, "genes", "perturbations"):
                if candidate in loaded:
                    loaded = loaded[candidate]
                    break
            else:
                raise KeyError(
                    f"{path} has none of the keys {key!r}, 'genes', 'perturbations'; it holds "
                    f"{sorted(loaded)[:5]}"
                )
        genes = [str(gene) for gene in loaded]
    else:
        genes = [
            line.strip()
            for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    logger.info("read %d perturbations for %s from %s", len(genes), key, path)
    return genes


def default_loaders(cfg: Config, stage: str) -> Mapping[str, DataLoader]:
    """Build a stage's loaders from the config, via the data layer.

    Pretraining splits on cell lines (leave-one-line-out over the seven public lines); fine-tuning
    splits on perturbations, because KOLF2.1J is one line and a line split has nothing to hold out.
    """
    from geneflow.data.loaders import build_dataloaders
    from geneflow.data.splits import ContextHeldOutSplit, HeldOutPerturbationSplit

    settings = stage_config(cfg, stage)
    if stage == "pretrain":
        split_cfg = dict(cfg.get("split", {}))
        lines = list(settings.get("cell_lines", []) or split_cfg.get("cell_lines", []) or [])
        if not lines:
            raise KeyError("stages.pretrain.cell_lines (or split.cell_lines) is not set")
        splitter = ContextHeldOutSplit(
            cell_lines=lines,
            n_val_lines=int(split_cfg.get("n_val_lines", 1)),
            seed=int(split_cfg.get("seed", 0)),
        )
        held_out = settings.get("held_out_line", split_cfg.get("held_out_line"))
        folds = splitter.folds()
        if held_out is None:
            split = folds[0]
        else:
            # Named rather than positional, and an error when the name is not a fold: a silent
            # fallback here would train the wrong fold and report it under the requested name.
            matches = [f for f in folds if held_out in f.test_lines]
            if not matches:
                raise KeyError(
                    f"held_out_line {held_out!r} is not one of the configured lines {lines}"
                )
            split = matches[0]
        return build_dataloaders(cfg, split)

    perturbations = _perturbation_list(settings, "perturbations")
    if not perturbations:
        raise KeyError(
            "stages.finetune.perturbations is not set; the fine-tuning subset has to be named or "
            "enumerated from the atlas before the loaders can be built"
        )
    held_out = _perturbation_list(settings, "held_out_perturbations")
    splitter = HeldOutPerturbationSplit(
        perturbations=perturbations,
        val_fraction=float(settings.get("val_fraction", 0.1)),
        test_fraction=float(settings.get("test_fraction", 0.1)),
        seed=int(settings.get("seed", 0)),
        held_out=held_out or None,
    )
    logger.info(
        "finetune split: %d perturbations, %s",
        len(perturbations),
        (
            f"{len(held_out)} held out by name"
            if held_out
            else f"{settings.get('test_fraction', 0.1):.0%} held out at random"
        ),
    )
    split = splitter.split(str(settings.get("cell_line", "KOLF2.1J")))
    return build_dataloaders(cfg, split)


def _stage_checkpoint_dir(
    cfg: Mapping[str, Any], stage: str, override: str | Path | None
) -> Path:
    if override is not None:
        return Path(override)
    settings = stage_config(cfg, stage)
    if settings.get("checkpoint_dir"):
        return Path(str(settings["checkpoint_dir"]))
    root = Path(str(cfg.get("train", {}).get("checkpoint_dir", "checkpoints")))
    return root / stage


def _fit_assembler(
    assembler: ConditioningAssembler,
    train_loader: DataLoader,
    cfg: Config,
) -> None:
    """Fit the conditioning assembler on the training side, before the field is built.

    Two reasons this has to happen here and not later. The cell-line context layer has width 0
    until it has seen control latents, and a velocity field built around a zero-width layer trains
    perfectly happily while conditioning on nothing at all — so ``build_velocity_field`` refuses,
    and this is what satisfies it. And the keys have to come from the training side only: fitting
    the per-layer standardisation over a held-out context would leak that context's control
    population into the model's input scaling, which is exactly the leak leave-one-line-out exists
    to prevent.

    The dataset is the source of both, rather than the config, because the dataset is already the
    training side: whatever the split decided is what it contains.
    """
    dataset = getattr(train_loader, "dataset", None)
    if dataset is None or not hasattr(dataset, "control_latents"):
        raise TypeError(
            "the training loader's dataset does not expose control_latents(); the conditioning "
            "assembler's cell-line context layer is fitted from each training context's own "
            "unperturbed population, so pass a pre-fitted assembler instead"
        )

    control_latents = dataset.control_latents()
    cell_lines = sorted(control_latents)
    target_genes = sorted({gene for _, gene in dataset.experiments})
    require = bool(dict(cfg.get("conditioning", {}) or {}).get("require_assets", True))
    logger.info(
        "fitting conditioning on %d training context(s) and %d target gene(s)%s",
        len(cell_lines),
        len(target_genes),
        "" if require else " (assets optional: missing ones will be masked)",
    )
    assembler.fit(
        cell_lines,
        target_genes,
        control_latents=control_latents,
        require_assets=require,
    )
    if getattr(assembler, "unavailable", None):
        logger.warning(
            "conditioning layer(s) running masked for want of their asset: %s",
            ", ".join(f"{name} ({why})" for name, why in assembler.unavailable.items()),
        )


def _run_stage(
    cfg: Config,
    stage: str,
    *,
    loaders: Mapping[str, DataLoader] | None,
    loader_factory: LoaderFactory | None,
    assembler: ConditioningAssembler | None,
    trainer: Trainer | None,
    checkpoint_dir: str | Path | None,
    device: str | None,
    init_from: str | Path | None,
    resume: str | Path | None,
) -> StageResult:
    """Shared body of :func:`pretrain` and :func:`finetune`."""
    units = stage_units(cfg, stage)
    settings = stage_config(cfg, stage)
    directory = _stage_checkpoint_dir(cfg, stage, checkpoint_dir)

    if loaders is None:
        factory = loader_factory or default_loaders
        loaders = factory(cfg, stage)
    for key in ("train", "val"):
        if key not in loaders:
            raise KeyError(f"stage {stage!r} needs a {key!r} loader, got {sorted(loaders)}")

    if trainer is None:
        if assembler is None:
            assembler = build_assembler(cfg, layers=settings.get("layers"))
        if not assembler.fitted:
            _fit_assembler(assembler, loaders["train"], cfg)
        overrides = {k: v for k, v in settings.items() if k in _TRAIN_KEYS}
        trainer = Trainer.from_config(
            cfg,
            assembler=assembler,
            total_steps=settings.get("total_steps"),
            checkpoint_dir=directory,
            device=device,
            overrides=overrides,
        )
    else:
        trainer.checkpoint_dir = directory

    if resume is not None:
        # A wall-time kill: everything comes back, counters included.
        trainer.load_checkpoint(resume, load_optimizer=True, load_state=True, load_rng=True)
        logger.info("stage %s resuming at epoch %d", stage, trainer.state.epoch)
    elif init_from is not None:
        # A new stage on old weights: weights only, fresh optimizer, fresh counters.
        # load_conditioning=False: this stage fitted its own conditioning above, over its own
        # contexts. Restoring the checkpoint's would replace it with the previous stage's, whose
        # per-line summaries do not include this stage's context, and the token would be masked on
        # every row for the whole run.
        trainer.load_checkpoint(
            init_from,
            load_optimizer=False,
            load_state=False,
            load_rng=False,
            load_conditioning=False,
        )
        logger.info("stage %s initialised from %s", stage, init_from)

    max_epochs = int(settings.get("max_epochs", cfg.get("train", {}).get("max_epochs", 200)))
    patience = settings.get("patience", cfg.get("train", {}).get("patience"))
    logger.info(
        "stage %s: units=%s epochs=%d patience=%s lr=%s freeze=%s -> %s",
        stage,
        units,
        max_epochs,
        patience,
        trainer.optimizer.param_groups[0]["lr"],
        settings.get("freeze", cfg.get("train", {}).get("freeze", "none")),
        directory,
    )

    state = trainer.fit(
        loaders["train"],
        loaders["val"],
        max_epochs=max_epochs,
        patience=int(patience) if patience is not None else None,
    )
    metrics = {}
    if state.history:
        metrics = {
            key[len("val/") :]: value
            for key, value in state.history[-1].items()
            if key.startswith("val/")
        }
    best = trainer.best_path if trainer.best_path.exists() else None
    return StageResult(
        stage=stage,
        checkpoint_dir=directory,
        last_checkpoint=trainer.last_path,
        best_checkpoint=best,
        state=state,
        metrics=metrics,
        units=units,
    )


#: ``train`` keys a stage may override. Listed rather than passed wholesale so that a stage
#: section cannot quietly redefine something the trainer reads from elsewhere.
_TRAIN_KEYS = frozenset(
    {
        "lr",
        "weight_decay",
        "betas",
        "optimizer",
        "scheduler",
        "warmup_steps",
        "min_lr_ratio",
        "grad_clip",
        "batch_size",
        "balance_cell_lines",
        "monitor",
        "min_delta",
        "checkpoint_every_steps",
        "max_val_experiments",
        "freeze",
        "device",
        "num_workers",
    }
)


def pretrain(
    cfg: Config,
    *,
    loaders: Mapping[str, DataLoader] | None = None,
    loader_factory: LoaderFactory | None = None,
    assembler: ConditioningAssembler | None = None,
    trainer: Trainer | None = None,
    checkpoint_dir: str | Path | None = None,
    device: str | None = None,
    resume: str | Path | None = None,
) -> StageResult:
    """Stage one: train on the seven public CRISPRi lines.

    Selection is leave-one-line-out, so the monitored metric is transfer to a context the
    gradient never saw — the property the fine-tuning stage then relies on.

    Args:
        cfg: The resolved config; see ``configs/train/pretrain.yaml``.
        loaders: Pre-built ``{"train": ..., "val": ...}``. Supplied by the tests and by any caller
            that has already loaded the populations.
        loader_factory: Builds them instead, given ``(cfg, stage)``. Defaults to
            :func:`default_loaders`.
        assembler: A fitted conditioning assembler; built from ``cfg`` when omitted.
        trainer: A pre-built trainer, for tests and for a hand-assembled run.
        checkpoint_dir: Overrides ``stages.pretrain.checkpoint_dir``.
        device: Overrides ``train.device``.
        resume: A ``last.pt`` to continue, after a wall-time kill.

    Returns:
        The stage's :class:`StageResult`; ``resume_from`` is what :func:`finetune` wants.
    """
    return _run_stage(
        cfg,
        "pretrain",
        loaders=loaders,
        loader_factory=loader_factory,
        assembler=assembler,
        trainer=trainer,
        checkpoint_dir=checkpoint_dir,
        device=device,
        init_from=None,
        resume=resume,
    )


def finetune(
    cfg: Config,
    pretrained: str | Path | None = None,
    *,
    loaders: Mapping[str, DataLoader] | None = None,
    loader_factory: LoaderFactory | None = None,
    assembler: ConditioningAssembler | None = None,
    trainer: Trainer | None = None,
    checkpoint_dir: str | Path | None = None,
    device: str | None = None,
    resume: str | Path | None = None,
) -> StageResult:
    """Stage two: continue on KOLF2.1J over a subset of its perturbations.

    The held-out perturbations are the ones the thesis predicts, so they are absent from both the
    training and the validation loader of this stage. Default freeze policy is ``none`` — full
    fine-tuning at a low learning rate; see
    :func:`~geneflow.training.trainer.apply_freeze_policy` for why, and
    ``stages.finetune.freeze: conditioning`` for the ablation arm.

    Args:
        cfg: The resolved config; see ``configs/train/finetune.yaml``.
        pretrained: Checkpoint from :func:`pretrain` to start from. Weights only: the optimizer,
            schedule and step counter start fresh. Required unless ``resume`` is given or
            ``stages.finetune.pretrained`` is set — fine-tuning from a random initialisation is
            not fine-tuning, so it is an error rather than a default.
        loaders: As in :func:`pretrain`.
        loader_factory: As in :func:`pretrain`.
        assembler: As in :func:`pretrain`.
        trainer: As in :func:`pretrain`.
        checkpoint_dir: Overrides ``stages.finetune.checkpoint_dir``.
        device: Overrides ``train.device``.
        resume: A ``last.pt`` of this stage to continue; takes precedence over ``pretrained``.
    """
    if pretrained is None:
        pretrained = stage_config(cfg, "finetune").get("pretrained")
    if resume is None and pretrained is None:
        raise ValueError(
            "finetune needs a pretrained checkpoint (argument, or stages.finetune.pretrained), "
            "or a resume path; starting stage two from scratch is not fine-tuning"
        )
    return _run_stage(
        cfg,
        "finetune",
        loaders=loaders,
        loader_factory=loader_factory,
        assembler=assembler,
        trainer=trainer,
        checkpoint_dir=checkpoint_dir,
        device=device,
        init_from=None if resume is not None else pretrained,
        resume=resume,
    )


def run_two_stage(
    cfg: Config,
    *,
    loader_factory: LoaderFactory | None = None,
    trainer_factory: Callable[[Config, str], Trainer] | None = None,
    checkpoint_root: str | Path | None = None,
    device: str | None = None,
    stages: Sequence[str] = STAGES,
) -> dict[str, StageResult]:
    """Run both stages back to back, handing stage one's selected checkpoint to stage two.

    Mostly for a local smoke run and for the tests: on the cluster the two stages are two LSF
    jobs (``sh scripts/hpc/submit.sh pretrain`` then ``finetune``), because stage one takes hours
    and a single job would risk both to one wall-time kill.

    Args:
        cfg: A config carrying both ``stages`` sections.
        loader_factory: Builds each stage's loaders; defaults to :func:`default_loaders`.
        trainer_factory: Builds each stage's trainer, given ``(cfg, stage)``. Stage two still
            loads stage one's weights into whatever this returns, so a factory that returns a
            freshly initialised trainer is fine. Defaults to :meth:`Trainer.from_config`.
        checkpoint_root: Parent directory; each stage writes to ``<root>/<stage>``.
        device: Overrides ``train.device``.
        stages: Which stages to run, in order.
    """
    results: dict[str, StageResult] = {}
    for stage in stages:
        directory = None if checkpoint_root is None else Path(checkpoint_root) / stage
        trainer = trainer_factory(cfg, stage) if trainer_factory else None
        if stage == "pretrain":
            results[stage] = pretrain(
                cfg,
                loader_factory=loader_factory,
                trainer=trainer,
                checkpoint_dir=directory,
                device=device,
            )
        else:
            previous = results.get("pretrain")
            results[stage] = finetune(
                cfg,
                pretrained=previous.resume_from if previous else None,
                loader_factory=loader_factory,
                trainer=trainer,
                checkpoint_dir=directory,
                device=device,
            )
    return results


__all__ = [
    "STAGES",
    "LoaderFactory",
    "MixedUnitsInStageError",
    "StageResult",
    "default_loaders",
    "finetune",
    "pretrain",
    "run_two_stage",
    "stage_config",
    "stage_datasets",
    "stage_units",
]
