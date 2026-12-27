"""The training loop.

Everything here runs on synthetic latents and a tiny velocity field. The real datasets live on the
DTU cluster and are not reachable from a laptop, so what these tests pin is the machinery the
cluster run depends on and which is expensive to debug at 48 h a job: that a step actually
descends, that a checkpoint round-trips exactly (weights, optimizer moments and step count alike,
since a 72 h wall-time kill is expected rather than exceptional), that early stopping fires, and
that a freeze policy freezes what it says it does.

They do not and cannot check that the model learns biology. See ``CELL_EVAL_UNVERIFIED`` for the
same caveat about the metrics.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from geneflow.conditioning.tokens import ConditioningTokens
from geneflow.models.flow_matching import ConditionalFlowMatcher
from geneflow.models.velocity_field import CrossAttentionVelocityField, VelocityField
from geneflow.training.losses import energy_distance
from geneflow.training.trainer import (
    Trainer,
    TrainerState,
    apply_freeze_policy,
    balance_weights,
    conditioning_parameters,
    cosine_schedule_with_warmup,
)
from geneflow.utils.config import load_config

LATENT_DIM = 6
LAYER_DIMS = {"cell_embedding": 4, "space": 5}


# --------------------------------------------------------------------------- stubs


class ParameterisedSource(nn.Module):
    """A conditioning source that owns parameters, standing in for the STRING GNN.

    The real sources are mostly frozen lookup tables; this one exists so the freeze-policy tests
    have something in the assembler that can actually move.
    """

    name = "space"
    key_kind = "target_gene"

    def __init__(self, dim: int = LAYER_DIMS["space"]) -> None:
        super().__init__()
        self.dim = dim
        self.project = nn.Linear(dim, dim)

    def embed(self, keys: list[str]) -> np.ndarray:
        raw = np.stack([_key_vector(key, self.dim) for key in keys])
        with torch.no_grad():
            return self.project(torch.as_tensor(raw)).numpy()

    def covers(self, keys: list[str]) -> np.ndarray:
        return np.ones(len(keys), dtype=bool)


class StubAssembler:
    """A :class:`~geneflow.conditioning.assembler.ConditioningAssembler` with the real one's shape.

    The real assembler's ``fit``/``assemble`` are still stubs and belong to another part of the
    tree, so the trainer is tested against the interface rather than the implementation: that is
    the whole point of the trainer taking the assembler as an argument.
    """

    def __init__(self, with_parameters: bool = False) -> None:
        self.sources: list[object] = [ParameterisedSource()] if with_parameters else []
        self.layer_names = list(LAYER_DIMS)

    def layer_dims(self) -> dict[str, int]:
        return dict(LAYER_DIMS)

    @property
    def dim(self) -> int:
        return sum(LAYER_DIMS.values())

    def assemble_blocks(
        self, cell_lines: list[str], target_genes: list[str], device: str = "cpu"
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        keys = {"cell_embedding": cell_lines, "space": target_genes}
        blocks = {
            name: torch.as_tensor(
                np.stack([_key_vector(key, dim) for key in keys[name]]), device=device
            )
            for name, dim in LAYER_DIMS.items()
        }
        coverage = {
            name: torch.ones(len(cell_lines), dtype=torch.bool, device=device)
            for name in LAYER_DIMS
        }
        return blocks, coverage

    def assemble(
        self, cell_lines: list[str], target_genes: list[str], device: str = "cpu"
    ) -> torch.Tensor:
        blocks, _ = self.assemble_blocks(cell_lines, target_genes, device=device)
        return torch.cat([blocks[name] for name in LAYER_DIMS], dim=-1)


def _key_vector(key: str, dim: int) -> np.ndarray:
    """A deterministic embedding of a string, so conditioning differs by key but never by run."""
    rng = np.random.default_rng(abs(hash(key)) % (2**32))
    return rng.normal(size=dim).astype(np.float32)


def make_batch(
    n_per_experiment: int = 8,
    experiments: tuple[tuple[str, str], ...] = (("K562", "GENE1"), ("HepG2", "GENE2")),
    shift: float = 1.0,
    seed: int = 0,
) -> dict[str, object]:
    """A batch whose target velocity is a constant, which is the trivially learnable target.

    ``z_perturbed = z_control + shift`` means the straight-line velocity is the same vector for
    every cell, so a field that cannot drive this loss down is broken rather than under-trained.
    """
    rng = np.random.default_rng(seed)
    rows = n_per_experiment * len(experiments)
    z_0 = rng.normal(size=(rows, LATENT_DIM)).astype(np.float32)
    z_1 = z_0 + shift
    cell_line: list[str] = []
    target_gene: list[str] = []
    for line, gene in experiments:
        cell_line.extend([line] * n_per_experiment)
        target_gene.extend([gene] * n_per_experiment)
    return {
        "z_control": torch.as_tensor(z_0),
        "z_perturbed": torch.as_tensor(z_1),
        "cell_line": cell_line,
        "target_gene": target_gene,
    }


def make_trainer(
    tmp_path: Path,
    *,
    with_parameters: bool = False,
    film: bool = False,
    lr: float = 1.0e-2,
    seed: int = 0,
    **kwargs: object,
) -> Trainer:
    torch.manual_seed(seed)
    assembler = StubAssembler(with_parameters=with_parameters)
    field: VelocityField | CrossAttentionVelocityField
    if film:
        field = VelocityField(
            latent_dim=LATENT_DIM, cond_dim=assembler.dim, width=16, depth=2, time_dim=8
        )
    else:
        field = CrossAttentionVelocityField(
            latent_dim=LATENT_DIM,
            layer_dims=assembler.layer_dims(),
            token_dim=8,
            width=16,
            depth=2,
            n_heads=2,
            time_dim=8,
        )
    matcher = ConditionalFlowMatcher(field)
    params = [p for p in matcher.parameters()] + [
        p for source in assembler.sources for p in source.parameters()  # type: ignore[attr-defined]
    ]
    optimizer = torch.optim.AdamW(params, lr=lr)
    defaults: dict[str, object] = {
        "device": "cpu",
        "checkpoint_dir": tmp_path / "ckpt",
        "sampling": {"n_steps": 4, "method": "euler"},
        "checkpoint_every_steps": None,
    }
    defaults.update(kwargs)
    return Trainer(matcher=matcher, assembler=assembler, optimizer=optimizer, **defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------- the loss


def test_energy_distance_is_zero_for_the_same_population() -> None:
    cells = torch.randn(64, LATENT_DIM)
    assert float(energy_distance(cells, cells)) == pytest.approx(0.0, abs=1e-5)


def test_energy_distance_grows_with_the_shift() -> None:
    observed = torch.randn(128, LATENT_DIM)
    near = observed + 0.5
    far = observed + 3.0
    assert float(energy_distance(near, observed)) < float(energy_distance(far, observed))


def test_energy_distance_handles_unequal_population_sizes() -> None:
    predicted = torch.randn(40, LATENT_DIM)
    observed = torch.randn(97, LATENT_DIM)
    assert float(energy_distance(predicted, observed)) >= 0.0


def test_energy_distance_rejects_mismatched_widths() -> None:
    with pytest.raises(ValueError, match="width"):
        energy_distance(torch.randn(8, 3), torch.randn(8, 4))


# --------------------------------------------------------------------- one step


def test_a_step_decreases_the_loss_on_a_trivially_learnable_target(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path)
    batch = make_batch()
    first = trainer.train_step(batch)["loss"]
    for _ in range(40):
        last = trainer.train_step(batch)["loss"]
    assert last < first
    assert trainer.state.step == 41


def test_the_film_field_trains_through_the_same_loop(tmp_path: Path) -> None:
    """The flat-vector baseline is the control for the attention model: it runs here too."""
    trainer = make_trainer(tmp_path, film=True)
    batch = make_batch()
    first = trainer.train_step(batch)["loss"]
    for _ in range(40):
        last = trainer.train_step(batch)["loss"]
    assert last < first


def test_the_cross_attention_path_builds_tokens(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path)
    assert trainer.uses_tokens
    cond = trainer.build_conditioning(["K562", "HepG2"], ["GENE1", "GENE2"])
    assert isinstance(cond.tokens, ConditioningTokens)
    assert cond.tokens.names == list(LAYER_DIMS)


def test_gradient_clipping_is_reported(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path, grad_clip=0.5)
    metrics = trainer.train_step(make_batch(shift=50.0))
    assert metrics["grad_norm"] > 0.0
    assert "lr" in metrics


def test_balance_weights_equalise_the_lines_in_a_batch() -> None:
    weights = balance_weights(["K562"] * 3 + ["HepG2"], device="cpu")
    assert float(weights[:3].sum()) == pytest.approx(float(weights[3]))


def test_the_scheduler_warms_up_then_decays() -> None:
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=1.0)
    scheduler = cosine_schedule_with_warmup(optimizer, warmup_steps=10, total_steps=100)
    seen = []
    for _ in range(100):
        seen.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert seen[0] < seen[9] <= 1.0
    assert seen[10] == pytest.approx(1.0, rel=1e-6)
    assert seen[-1] < seen[10]


def test_an_unknown_batch_type_is_refused(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path)
    with pytest.raises(TypeError, match="PerturbationBatch"):
        trainer.train_step(object())


# --------------------------------------------------------------------- validate


def test_validate_reports_the_population_distance_per_line(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path)
    metrics = trainer.validate([make_batch(), make_batch(seed=1)])
    assert metrics["n_experiments"] == 4
    assert "energy_distance/K562" in metrics
    assert "energy_distance/HepG2" in metrics
    assert metrics["energy_distance"] >= 0.0
    assert metrics["flow_loss"] >= 0.0
    assert metrics["mmd"] >= 0.0


def test_validate_skips_single_cell_experiments(tmp_path: Path) -> None:
    """A one-cell population has no within-population term; following it is following noise."""
    trainer = make_trainer(tmp_path)
    batch = make_batch(n_per_experiment=1)
    metrics = trainer.validate([batch])
    assert metrics["n_experiments"] == 0


def test_validate_leaves_the_weights_alone(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path)
    before = [p.detach().clone() for p in trainer.matcher.parameters()]
    trainer.validate([make_batch()])
    for old, new in zip(before, trainer.matcher.parameters(), strict=True):
        assert torch.equal(old, new)


# ------------------------------------------------------------------ fit and stop


def test_fit_records_history_and_writes_both_checkpoints(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path)
    batches = [make_batch(), make_batch(seed=1)]
    state = trainer.fit(batches, batches, max_epochs=2)
    assert state.epoch == 2
    assert len(state.history) == 2
    assert trainer.last_path.exists()
    assert trainer.best_path.exists()
    assert {"epoch", "step", "train/loss", "val/energy_distance"} <= set(state.history[0])


def test_early_stopping_fires_when_the_metric_stops_improving(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path)
    # A metric that never improves, so patience is the only thing that can end the run.
    trainer.validate = lambda loader: {"energy_distance": 1.0, "flow_loss": 1.0}  # type: ignore[method-assign]
    batches = [make_batch()]
    state = trainer.fit(batches, batches, max_epochs=20, patience=3)
    assert state.stopped_early
    # One epoch sets the best, three more exhaust the patience.
    assert state.epoch == 4
    assert state.epochs_without_improvement == 3


def test_a_finished_early_stopped_run_is_not_restarted(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path)
    trainer.state.stopped_early = True
    trainer.state.epoch = 7
    state = trainer.fit([make_batch()], [make_batch()], max_epochs=20, patience=3)
    assert state.epoch == 7
    assert state.step == 0


def test_fit_refuses_an_empty_training_loader(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path)
    with pytest.raises(ValueError, match="no batches"):
        trainer.fit([], [make_batch()], max_epochs=1)


# ------------------------------------------------------------------ checkpoints


def test_checkpoint_resume_round_trips_exactly(tmp_path: Path) -> None:
    """Weights, optimizer moments, schedule and counters all come back.

    This is the test the 72 h wall-time limit is riding on: a resume that restores the weights but
    not the Adam state or the step count is not a resumed run, it is a differently-initialised one.
    """
    trainer = make_trainer(tmp_path, seed=0)
    trainer.scheduler = cosine_schedule_with_warmup(
        trainer.optimizer, warmup_steps=2, total_steps=50
    )
    batch = make_batch()
    for _ in range(5):
        trainer.train_step(batch)
    trainer.state.best_metric = 0.25
    trainer.state.epoch = 3
    trainer.state.epochs_without_improvement = 1
    path = tmp_path / "resume.pt"
    trainer.save_checkpoint(path)

    # A second trainer with a different initialisation, so equality after loading means the
    # checkpoint carried the values rather than the seed.
    revived = make_trainer(tmp_path, seed=99)
    revived.scheduler = cosine_schedule_with_warmup(
        revived.optimizer, warmup_steps=2, total_steps=50
    )
    assert not _same_weights(trainer, revived)

    state = revived.load_checkpoint(path)
    assert _same_weights(trainer, revived)
    assert state.step == 5
    assert state.epoch == 3
    assert state.best_metric == pytest.approx(0.25)
    assert state.epochs_without_improvement == 1
    assert _same_optimizer(trainer, revived), "Adam moments did not come back"
    assert (
        revived.scheduler.state_dict()["last_epoch"]
        == trainer.scheduler.state_dict()["last_epoch"]
    )
    assert revived.optimizer.param_groups[0]["lr"] == trainer.optimizer.param_groups[0]["lr"]


def test_resume_continues_the_epoch_count_rather_than_restarting(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path)
    batches = [make_batch()]
    trainer.fit(batches, batches, max_epochs=2)
    steps_after_two = trainer.state.step

    revived = make_trainer(tmp_path, seed=99)
    revived.load_checkpoint(trainer.last_path)
    assert revived.state.epoch == 2
    revived.fit(batches, batches, max_epochs=4)
    assert revived.state.epoch == 4
    # Two more epochs of one batch each, not four.
    assert revived.state.step == steps_after_two + 2


def test_a_checkpoint_from_another_format_is_refused(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path)
    path = tmp_path / "old.pt"
    trainer.save_checkpoint(path)
    payload = torch.load(path, weights_only=False)
    payload["format"] = 999
    torch.save(payload, path)
    with pytest.raises(ValueError, match="checkpoint format"):
        trainer.load_checkpoint(path)


def test_loading_weights_only_leaves_the_counters_at_zero(tmp_path: Path) -> None:
    """What a new stage wants: the pretrained weights, a fresh optimizer and a fresh clock."""
    trainer = make_trainer(tmp_path)
    for _ in range(3):
        trainer.train_step(make_batch())
    path = tmp_path / "stage1.pt"
    trainer.save_checkpoint(path)

    revived = make_trainer(tmp_path, seed=99)
    state = revived.load_checkpoint(path, load_optimizer=False, load_state=False)
    assert _same_weights(trainer, revived)
    assert state == TrainerState()
    assert revived.optimizer.state_dict()["state"] == {}


# ---------------------------------------------------------------- freeze policy


def test_the_default_policy_trains_everything(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path, with_parameters=True)
    frozen = apply_freeze_policy(trainer.matcher, trainer.assembler, "none")
    assert frozen == []
    assert all(p.requires_grad for p in trainer.matcher.parameters())


def test_freezing_the_conditioning_freezes_the_tokenizer_and_the_sources(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path, with_parameters=True)
    frozen = apply_freeze_policy(trainer.matcher, trainer.assembler, "conditioning")
    assert frozen, "expected the tokenizer and the parameterised source to be frozen"

    expected = {id(p) for p in conditioning_parameters(trainer.matcher, trainer.assembler)}
    assert {id(p) for p in frozen} == expected
    assert all(not p.requires_grad for p in frozen)
    # The cross-attention blocks read the tokens, they do not produce them: freezing them would
    # freeze the transport, which is the thing a fine-tune is supposed to adapt.
    assert any(p.requires_grad for p in trainer.matcher.field.blocks.parameters())


def test_frozen_parameters_do_not_move_while_the_field_does(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path, with_parameters=True)
    frozen = apply_freeze_policy(trainer.matcher, trainer.assembler, "conditioning")
    before_frozen = [p.detach().clone() for p in frozen]
    trainable = [p for p in trainer.matcher.parameters() if p.requires_grad]
    before_trainable = [p.detach().clone() for p in trainable]

    batch = make_batch()
    for _ in range(10):
        trainer.train_step(batch)

    for old, new in zip(before_frozen, frozen, strict=True):
        assert torch.equal(old, new)
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before_trainable, trainable, strict=True)
    )


def test_freezing_the_field_is_the_mirror_image(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path, with_parameters=True)
    frozen = apply_freeze_policy(trainer.matcher, trainer.assembler, "field")
    frozen_ids = {id(p) for p in frozen}
    for param in conditioning_parameters(trainer.matcher, trainer.assembler):
        assert id(param) not in frozen_ids
        assert param.requires_grad


def test_an_unknown_freeze_policy_is_refused(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path)
    with pytest.raises(ValueError, match="unknown freeze policy"):
        apply_freeze_policy(trainer.matcher, trainer.assembler, "most-of-it")


def test_a_policy_is_reapplied_cleanly(tmp_path: Path) -> None:
    """Switching back to full training has to undo the previous freeze, not layer on top of it."""
    trainer = make_trainer(tmp_path, with_parameters=True)
    apply_freeze_policy(trainer.matcher, trainer.assembler, "conditioning")
    apply_freeze_policy(trainer.matcher, trainer.assembler, "none")
    assert all(p.requires_grad for p in trainer.matcher.parameters())


# ------------------------------------------------------------- from_config


def test_from_config_refuses_an_unfitted_conditioning_source(tmp_path: Path) -> None:
    """A zero-width layer means the assembler has not been fitted yet.

    ``CellEmbeddingContext`` learns its width from the control latents it summarises, so a field
    built before that has a zero-element projection: it trains happily and conditions on nothing.
    """
    from geneflow.training.trainer import build_assembler

    cfg = load_config(Path("configs/train/pretrain.yaml"))
    assembler = build_assembler(cfg)
    assert assembler.layer_dims()["cell_embedding"] == 0
    with pytest.raises(ValueError, match="width 0"):
        Trainer.from_config(cfg, assembler=assembler, device="cpu", checkpoint_dir=tmp_path)


def test_from_config_builds_the_configured_model(tmp_path: Path) -> None:
    from geneflow.training.trainer import build_assembler

    cfg = load_config(Path("configs/train/finetune.yaml"))
    assembler = build_assembler(cfg)
    # Fit the cell-line context the way a real run does, from the training lines' control cells.
    assembler.sources[0].fit({"KOLF2.1J": np.zeros((8, 128), dtype=np.float32)})

    trainer = Trainer.from_config(cfg, assembler=assembler, device="cpu", checkpoint_dir=tmp_path)
    assert isinstance(trainer.matcher.field, CrossAttentionVelocityField)
    assert trainer.matcher.field.latent_dim == 128
    # Not a population distance. energy_distance and mmd both reward a model that barely moves
    # the cells, so selecting on either picks the least-trained checkpoint; measured over 1, 2 and
    # 3 donors they rose while the held-out flow loss fell.
    assert trainer.monitor == "flow_loss"
    assert trainer.monitor not in {"energy_distance", "mmd"}
    assert trainer.grad_clip == 1.0
    assert not trainer.balance_cell_lines  # one context, nothing to balance
    assert isinstance(trainer.optimizer, torch.optim.AdamW)


def test_build_assembler_narrows_to_the_requested_layers() -> None:
    from geneflow.training.trainer import build_assembler

    cfg = load_config(Path("configs/train/pretrain.yaml"))
    assembler = build_assembler(cfg, layers=["space"])
    assert [source.name for source in assembler.sources] == ["space"]


def test_build_assembler_refuses_a_model_with_no_conditioning() -> None:
    from geneflow.training.trainer import build_assembler

    cfg = load_config(Path("configs/train/pretrain.yaml"))
    with pytest.raises(ValueError, match="no conditioning sources"):
        build_assembler(cfg, layers=[])


# ---------------------------------------------------------------------- helpers


def _same_weights(left: Trainer, right: Trainer) -> bool:
    a = left.matcher.state_dict()
    b = right.matcher.state_dict()
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _same_optimizer(left: Trainer, right: Trainer) -> bool:
    a = left.optimizer.state_dict()["state"]
    b = right.optimizer.state_dict()["state"]
    if a.keys() != b.keys():
        return False
    for key in a:
        for name, value in a[key].items():
            other = b[key][name]
            if isinstance(value, torch.Tensor):
                if not torch.equal(value, other):
                    return False
            elif value != other:
                return False
    return True


def test_validate_reports_discrimination_in_range(tmp_path: Path) -> None:
    """Discrimination is a normalised rank, so it has to land in [0, 1] and be per line."""
    trainer = make_trainer(tmp_path)
    # Discrimination ranks a perturbation against the OTHER perturbations of the same line, so a
    # line needs at least two of them. The default fixture has one gene per line, which is why
    # this passes its own experiment list.
    experiments = (("K562", "GENE1"), ("K562", "GENE2"), ("HepG2", "GENE3"), ("HepG2", "GENE4"))
    metrics = trainer.validate([make_batch(experiments=experiments)])
    assert 0.0 <= metrics["pert_discrimination"] <= 1.0
    assert "pert_discrimination/K562" in metrics
    assert "pert_discrimination/HepG2" in metrics
    assert metrics["n_discriminated"] == 4


def test_validate_does_not_discriminate_against_one_perturbation(tmp_path: Path) -> None:
    """With a single perturbation in a line there is nothing to be specific against.

    `perturbation_discrimination` raises on one gene rather than inventing a rank, so validate has
    to skip that line. A silent 0.0 here would look like a perfect model.
    """
    trainer = make_trainer(tmp_path)
    batch = make_batch(experiments=(("K562", "GENE1"),))
    metrics = trainer.validate([batch])
    assert math.isnan(metrics["pert_discrimination"])
    assert metrics["n_discriminated"] == 0
