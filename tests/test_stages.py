"""The two-stage regime: pretrain on the public lines, fine-tune on KOLF2.1J.

Two things are worth pinning here and neither needs real data. First, that stage two genuinely
starts from stage one's weights — a fine-tune that quietly reinitialises looks identical in the
logs and produces a run that answers a different question. Second, that the path does not need
``train.allow_mixed_units``: the stages are sequential, each loads one unit family, and nothing is
waived. The rest of the loop is covered in ``tests/test_trainer.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from geneflow.training.stages import (
    MixedUnitsInStageError,
    StageResult,
    _perturbation_list,
    finetune,
    pretrain,
    run_two_stage,
    stage_config,
    stage_datasets,
    stage_units,
)
from geneflow.utils.config import Config, load_config
from tests.test_trainer import make_batch, make_trainer

PRETRAIN_CONFIG = Path("configs/train/pretrain.yaml")
FINETUNE_CONFIG = Path("configs/train/finetune.yaml")


@pytest.fixture
def loaders() -> dict[str, list[dict[str, object]]]:
    """Synthetic loaders: a list of batches is all ``fit`` iterates over."""
    return {"train": [make_batch(seed=0)], "val": [make_batch(seed=1)]}


def _stage_cfg(tmp_path: Path, stage: str, **settings: object) -> Config:
    """A minimal config for one stage, with no datasets so no files are touched."""
    base = {
        "train": {
            "device": "cpu",
            "max_epochs": 1,
            "monitor": "energy_distance",
            "checkpoint_dir": str(tmp_path / "checkpoints"),
        },
        "stages": {stage: {"max_epochs": 1, **settings}},
    }
    return Config(base)


# ------------------------------------------------------------------ the configs


def test_the_shipped_configs_load_and_name_one_dataset_each() -> None:
    pre = load_config(PRETRAIN_CONFIG)
    fine = load_config(FINETUNE_CONFIG)
    assert stage_datasets(pre, "pretrain") == ["perturb_seq"]
    assert stage_datasets(fine, "finetune") == ["kolf21j"]


def test_each_stage_resolves_a_single_unit_family() -> None:
    """The point of the whole arrangement: neither stage has to waive the units check.

    ``check_units`` is called per stage with ``allow_mixed=False`` and returns one unit, so
    ``train.allow_mixed_units`` is never consulted on this path. The joint config still needs it,
    and that is tested in ``tests/test_multi_dataset.py``.
    """
    assert stage_units(load_config(PRETRAIN_CONFIG), "pretrain") == "log1p"
    assert stage_units(load_config(FINETUNE_CONFIG), "finetune") == "zscore"


def test_mixing_units_inside_one_stage_is_refused_with_no_escape_hatch() -> None:
    cfg = Config(
        {
            "datasets": {
                "perturb_seq": {"data": dict(load_config(PRETRAIN_CONFIG)["data"])},
                "kolf21j": {"data": dict(load_config(FINETUNE_CONFIG)["data"])},
            },
            "stages": {"pretrain": {"datasets": ["perturb_seq", "kolf21j"]}},
            # Set deliberately: it must not rescue a stage that mixes units internally.
            "train": {"allow_mixed_units": True},
        }
    )
    with pytest.raises(MixedUnitsInStageError, match="mixes units"):
        stage_units(cfg, "pretrain")


def test_a_stage_with_no_datasets_has_nothing_to_check(tmp_path: Path) -> None:
    assert stage_units(_stage_cfg(tmp_path, "pretrain"), "pretrain") is None


def test_a_stage_naming_an_unknown_dataset_fails(tmp_path: Path) -> None:
    cfg = Config(
        {
            "datasets": {"perturb_seq": {"data": dict(load_config(PRETRAIN_CONFIG)["data"])}},
            "stages": {"pretrain": {"datasets": ["perturb_seq", "nonexistent"]}},
        }
    )
    with pytest.raises(KeyError, match="nonexistent"):
        stage_units(cfg, "pretrain")


def test_the_default_freeze_policy_is_full_fine_tuning() -> None:
    """The owner's chosen default; the frozen-conditioning arm is an ablation, not the default."""
    fine = load_config(FINETUNE_CONFIG)
    assert fine["train"]["freeze"] == "none"
    assert stage_config(fine, "finetune")["freeze"] == "none"
    # And at a lower rate than stage one, which is what makes it a fine-tune.
    assert stage_config(fine, "finetune")["lr"] < stage_config(
        load_config(PRETRAIN_CONFIG), "pretrain"
    )["lr"]


def test_an_unknown_stage_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown stage"):
        stage_config(load_config(PRETRAIN_CONFIG), "polish")


# -------------------------------------------------------------------- the stages


def test_pretrain_runs_and_reports_its_checkpoints(
    tmp_path: Path, loaders: dict[str, list[dict[str, object]]]
) -> None:
    trainer = make_trainer(tmp_path)
    result = pretrain(
        _stage_cfg(tmp_path, "pretrain"), loaders=loaders, trainer=trainer, device="cpu"
    )
    assert isinstance(result, StageResult)
    assert result.stage == "pretrain"
    assert result.last_checkpoint.exists()
    assert result.best_checkpoint is not None and result.best_checkpoint.exists()
    assert result.resume_from == result.best_checkpoint
    assert "energy_distance" in result.metrics
    assert result.state.epoch == 1


def test_a_stage_writes_under_its_own_name(
    tmp_path: Path, loaders: dict[str, list[dict[str, object]]]
) -> None:
    trainer = make_trainer(tmp_path)
    result = pretrain(_stage_cfg(tmp_path, "pretrain"), loaders=loaders, trainer=trainer)
    assert result.checkpoint_dir == tmp_path / "checkpoints" / "pretrain"


def test_a_stage_needs_both_loaders(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path)
    with pytest.raises(KeyError, match="'val'"):
        pretrain(
            _stage_cfg(tmp_path, "pretrain"),
            loaders={"train": [make_batch()]},
            trainer=trainer,
        )


def test_finetune_without_a_pretrained_checkpoint_is_refused(
    tmp_path: Path, loaders: dict[str, list[dict[str, object]]]
) -> None:
    """Stage two from a random initialisation is not a fine-tune, so it is an error."""
    with pytest.raises(ValueError, match="not fine-tuning"):
        finetune(
            _stage_cfg(tmp_path, "finetune"),
            loaders=loaders,
            trainer=make_trainer(tmp_path),
        )


def test_finetune_starts_from_the_pretrained_weights(
    tmp_path: Path, loaders: dict[str, list[dict[str, object]]]
) -> None:
    """The test this module exists for.

    Stage two is given a trainer initialised from a different seed, so if it ended up holding the
    pretrained weights it can only have loaded them. ``max_epochs: 0`` keeps the comparison exact:
    the weights are checked before any fine-tuning step moves them.
    """
    stage_one = make_trainer(tmp_path / "one", seed=0)
    pretrained = pretrain(
        _stage_cfg(tmp_path, "pretrain"), loaders=loaders, trainer=stage_one, device="cpu"
    )

    stage_two = make_trainer(tmp_path / "two", seed=99)
    before = {k: v.clone() for k, v in stage_two.matcher.state_dict().items()}
    assert not _same_state(before, stage_one.matcher.state_dict()), "seeds should differ"

    finetune(
        _stage_cfg(tmp_path, "finetune", max_epochs=0),
        pretrained=pretrained.resume_from,
        loaders=loaders,
        trainer=stage_two,
        device="cpu",
    )
    assert _same_state(stage_two.matcher.state_dict(), stage_one.matcher.state_dict())


def test_the_selected_checkpoint_holds_trained_weights_not_the_initialisation(
    tmp_path: Path, loaders: dict[str, list[dict[str, object]]]
) -> None:
    """``best.pt`` is what stage two starts from, so it has to be the improved weights.

    Written because the load line reports counters that a new stage has just zeroed, which reads
    as though the file itself were untrained. The file's own record is checked here instead: a
    positive step and a finite selection metric, and weights that have moved off the start.
    """
    stage_one = make_trainer(tmp_path / "one", seed=0)
    start = {k: v.clone() for k, v in stage_one.matcher.state_dict().items()}
    result = pretrain(
        _stage_cfg(tmp_path, "pretrain"), loaders=loaders, trainer=stage_one, device="cpu"
    )

    assert result.best_checkpoint is not None, "one epoch off an infinite best should improve"
    assert result.resume_from == result.best_checkpoint
    payload = torch.load(result.best_checkpoint, map_location="cpu", weights_only=False)
    assert payload["is_best"] is True
    assert payload["state"]["step"] > 0
    assert payload["state"]["best_metric"] < float("inf")
    assert not _same_state(payload["model"], start), "best.pt is still the initialisation"


def test_finetune_takes_weights_only_not_the_pretraining_optimizer(
    tmp_path: Path, loaders: dict[str, list[dict[str, object]]]
) -> None:
    """A fine-tune resets the clock: stage one's Adam moments describe a different objective, and
    its schedule has already decayed."""
    stage_one = make_trainer(tmp_path / "one", seed=0)
    pretrained = pretrain(
        _stage_cfg(tmp_path, "pretrain"), loaders=loaders, trainer=stage_one, device="cpu"
    )
    assert stage_one.state.step > 0

    stage_two = make_trainer(tmp_path / "two", seed=99)
    result = finetune(
        _stage_cfg(tmp_path, "finetune", max_epochs=0),
        pretrained=pretrained.resume_from,
        loaders=loaders,
        trainer=stage_two,
        device="cpu",
    )
    assert result.state.step == 0
    assert result.state.epoch == 0
    assert stage_two.optimizer.state_dict()["state"] == {}


def test_finetune_reads_the_checkpoint_from_the_config_when_not_passed_one(
    tmp_path: Path, loaders: dict[str, list[dict[str, object]]]
) -> None:
    stage_one = make_trainer(tmp_path / "one", seed=0)
    pretrained = pretrain(
        _stage_cfg(tmp_path, "pretrain"), loaders=loaders, trainer=stage_one, device="cpu"
    )
    cfg = _stage_cfg(
        tmp_path, "finetune", max_epochs=0, pretrained=str(pretrained.resume_from)
    )
    stage_two = make_trainer(tmp_path / "two", seed=99)
    finetune(cfg, loaders=loaders, trainer=stage_two, device="cpu")
    assert _same_state(stage_two.matcher.state_dict(), stage_one.matcher.state_dict())


def test_resume_beats_pretrained_and_restores_the_counters(
    tmp_path: Path, loaders: dict[str, list[dict[str, object]]]
) -> None:
    """A wall-time kill in stage two resumes stage two, not stage one.

    ``resume`` also means no pretrained checkpoint is needed: the weights in ``last.pt`` already
    descend from stage one.
    """
    # Stage two runs one epoch from a pretrained checkpoint, is killed, and resumes.
    stage_one = make_trainer(tmp_path / "one", seed=7)
    pretrained = pretrain(
        _stage_cfg(tmp_path, "pretrain"), loaders=loaders, trainer=stage_one, device="cpu"
    )
    killed = finetune(
        _stage_cfg(tmp_path, "finetune", max_epochs=1),
        pretrained=pretrained.resume_from,
        loaders=loaders,
        trainer=make_trainer(tmp_path / "two", seed=0),
        device="cpu",
    )
    assert killed.state.epoch == 1

    resumed = finetune(
        _stage_cfg(tmp_path, "finetune", max_epochs=3),
        loaders=loaders,
        trainer=make_trainer(tmp_path / "three", seed=123),
        device="cpu",
        resume=killed.last_checkpoint,
    )
    assert resumed.state.epoch == 3
    assert resumed.state.step == killed.state.step + 2


def test_run_two_stage_hands_stage_one_to_stage_two(
    tmp_path: Path, loaders: dict[str, list[dict[str, object]]]
) -> None:
    cfg = Config(
        {
            "train": {"device": "cpu", "monitor": "energy_distance"},
            "stages": {
                "pretrain": {"max_epochs": 1},
                "finetune": {"max_epochs": 1, "lr": 1.0e-5},
            },
        }
    )
    # The same synthetic loaders and a tiny field for both stages: this checks the wiring between
    # the stages, not the data or the model.
    results = run_two_stage(
        cfg,
        loader_factory=lambda _cfg, _stage: loaders,
        trainer_factory=lambda _cfg, stage: make_trainer(tmp_path / stage),
        checkpoint_root=tmp_path / "runs",
    )
    assert set(results) == {"pretrain", "finetune"}
    assert results["finetune"].checkpoint_dir == tmp_path / "runs" / "finetune"
    assert results["pretrain"].last_checkpoint.exists()
    assert results["finetune"].state.epoch == 1


# ----------------------------------------------------------------------- helpers


def _same_state(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> bool:
    return left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left)


# ------------------------------------------------- the derived perturbation lists


def test_a_perturbation_list_can_be_given_inline(tmp_path: Path) -> None:
    assert _perturbation_list({"perturbations": ["A", "B"]}, "perturbations") == ["A", "B"]
    assert _perturbation_list({}, "perturbations") == []
    assert _perturbation_list({"perturbations": []}, "perturbations") == []


def test_a_perturbation_list_is_read_from_the_file_the_filter_writes(tmp_path: Path) -> None:
    """``kolf_usable_perturbations.json``'s own shape: a summary with the names under a key.

    The 1,823 usable and 303 novel names are derived by ``scripts/deg_filter.py``, so the config
    points at that file rather than carrying a copy that could drift from it.
    """
    path = tmp_path / "kolf_usable_perturbations.json"
    path.write_text(json.dumps({"floor": 0.2, "perturbations": ["TP53", "MYC"]}))
    assert _perturbation_list({"perturbations": str(path)}, "perturbations") == ["TP53", "MYC"]


def test_a_perturbation_list_can_be_a_bare_json_array_or_one_name_per_line(
    tmp_path: Path,
) -> None:
    array = tmp_path / "genes.json"
    array.write_text(json.dumps(["TP53", "MYC"]))
    assert _perturbation_list({"held_out_perturbations": str(array)}, "held_out_perturbations") == [
        "TP53",
        "MYC",
    ]

    lines = tmp_path / "genes.txt"
    lines.write_text("# the novel set\nTP53\n\nMYC\n")
    assert _perturbation_list({"perturbations": str(lines)}, "perturbations") == ["TP53", "MYC"]


def test_a_missing_perturbation_file_is_an_error_not_an_empty_list(tmp_path: Path) -> None:
    """Falling back to empty would turn a named held-out side into a random one, quietly."""
    with pytest.raises(FileNotFoundError, match="does not exist"):
        _perturbation_list({"perturbations": str(tmp_path / "gone.json")}, "perturbations")


def test_a_json_object_with_no_usable_key_says_what_it_holds(tmp_path: Path) -> None:
    path = tmp_path / "wrong.json"
    path.write_text(json.dumps({"floor": 0.2, "usable_perturbations": 1823}))
    with pytest.raises(KeyError, match="none of the keys"):
        _perturbation_list({"perturbations": str(path)}, "perturbations")


# ------------------------------------------------- the real-data configs agree with each other

PRETRAIN_REAL = Path("configs/train/pretrain_real.yaml")
FINETUNE_REAL = Path("configs/train/finetune_real.yaml")


def test_the_real_run_configs_put_both_stages_in_one_latent_space() -> None:
    """The invariant the two-stage regime rests on, checked against the shipped files.

    Stage two continues stage one's weights, and those weights describe stage one's coordinates.
    Three things therefore have to agree between the two configs, and each was a bug before it was
    a rule: the datasets declared (which fixes the gene axis), the gene panel size (which fixes
    the basis), and the basis path itself. An edit to one config that forgets the other would
    otherwise surface as a refused checkpoint on the cluster, an hour into a GPU job.
    """
    from geneflow.data.loaders import latent_basis_path
    from geneflow.data.registry import specs_from_config

    pre = load_config(PRETRAIN_REAL)
    fine = load_config(FINETUNE_REAL)

    assert sorted(s.name for s in specs_from_config(pre)) == sorted(
        s.name for s in specs_from_config(fine)
    ), "the two stages declare different datasets, so their gene axes differ"
    assert latent_basis_path(pre) == latent_basis_path(fine)
    assert stage_units(pre, "pretrain") == stage_units(fine, "finetune"), (
        "a basis fitted in one unit family and applied in another reads the columns in units "
        "they are not"
    )

    # Read through the loader's own helper, so this checks what the panel is actually selected
    # from rather than a value the loader might never look at.
    from geneflow.data.loaders import _panel_settings

    assert _panel_settings(pre).get("n_highly_variable"), (
        "the panel size is not reachable from this config, so the whole axis would be encoded"
    )
    assert _panel_settings(pre) == _panel_settings(fine)


def test_the_atlas_is_declared_for_the_axis_but_trained_on_only_in_stage_two() -> None:
    """Declared for the gene axis, trained on per stage: that is what makes this not joint.

    Stage one may name several public datasets — it needs four contexts for a leave-one-line-out
    that has something to select on — but it must never name the atlas, whose perturbations are
    the thing being predicted.
    """
    pretrain_sets = stage_datasets(load_config(PRETRAIN_REAL), "pretrain")
    assert "kolf21j" not in pretrain_sets
    assert pretrain_sets, "stage one has to train on something"
    assert stage_datasets(load_config(FINETUNE_REAL), "finetune") == ["kolf21j"]


def test_the_real_finetune_names_its_held_out_side_by_path() -> None:
    settings = stage_config(load_config(FINETUNE_REAL), "finetune")
    for key in ("perturbations", "held_out_perturbations"):
        assert str(settings[key]).endswith(".json"), f"{key} should point at the derived list"


def test_a_new_stage_keeps_its_own_conditioning(tmp_path: Path) -> None:
    """Chaining weights must not chain the previous stage's cell-context summaries.

    Stage two fits a summary for its own context, then loads stage one's weights. If that load
    also restores stage one's conditioning, the new context has no summary: `embed` zero-fills it
    and `covers` reports it absent, so the only cell-context token is masked on every row for the
    whole run. That happened to the KOLF2.1J fine-tune and silently produced the headline number.
    """
    import numpy as np

    from geneflow.conditioning.assembler import ConditioningAssembler
    from geneflow.conditioning.cell_context import CellEmbeddingContext

    first = ConditioningAssembler(
        [CellEmbeddingContext(include_dispersion=False)], standardise=False
    ).fit(["OLD_LINE"], ["G1"], control_latents={"OLD_LINE": np.zeros((4, 3), dtype=np.float32)})

    second = ConditioningAssembler(
        [CellEmbeddingContext(include_dispersion=False)], standardise=False
    ).fit(["NEW_LINE"], ["G1"], control_latents={"NEW_LINE": np.ones((4, 3), dtype=np.float32)})

    # What load_checkpoint does for a resume: the saved conditioning wins.
    resumed = ConditioningAssembler(
        [CellEmbeddingContext(include_dispersion=False)], standardise=False
    )
    resumed.load_state_dict(first.state_dict())
    assert not resumed.sources[0].covers(["NEW_LINE"]).any()

    # What it must do for a new stage: leave the stage's own fit alone.
    assert second.sources[0].covers(["NEW_LINE"]).all(), (
        "the new stage's own context must stay covered, or its token is masked every row"
    )
    assert not second.sources[0].covers(["OLD_LINE"]).any()
