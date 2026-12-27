"""KOLF2.1J: one context, so held-out perturbations rather than a held-out line."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from geneflow.data.loaders import (
    CONTROL_GROUP,
    GroupBudget,
    load_kolf21j,
    load_population,
    plan_rows,
    read_h5ad_obs,
)
from geneflow.data.preprocessing import filter_by_de_count, normalise_counts, zscore_against_ntc
from geneflow.data.registry import DatasetSpec, specs_from_config
from geneflow.data.splits import HeldOutPerturbationSplit, PerturbationSplitSpec
from geneflow.utils.config import load_config
from tests.test_loader_h5ad import write_h5ad

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PERTURBATIONS = [f"GENE{i:03d}" for i in range(100)]


# --------------------------------------------------------------------------- split


@pytest.fixture
def splitter() -> HeldOutPerturbationSplit:
    return HeldOutPerturbationSplit(PERTURBATIONS, seed=1)


def test_split_partitions_the_perturbations(splitter: HeldOutPerturbationSplit) -> None:
    split = splitter.split("KOLF2.1J")
    everything = (
        split.train_perturbations + split.val_perturbations + split.test_perturbations
    )
    assert sorted(everything) == PERTURBATIONS
    assert split.n_perturbations == len(PERTURBATIONS)


def test_split_is_deterministic_given_the_seed() -> None:
    a = HeldOutPerturbationSplit(PERTURBATIONS, seed=3).split("KOLF2.1J")
    b = HeldOutPerturbationSplit(PERTURBATIONS, seed=3).split("KOLF2.1J")
    assert a.test_perturbations == b.test_perturbations


def test_different_seeds_give_different_test_sets() -> None:
    a = HeldOutPerturbationSplit(PERTURBATIONS, seed=1).split("KOLF2.1J")
    b = HeldOutPerturbationSplit(PERTURBATIONS, seed=2).split("KOLF2.1J")
    assert a.test_perturbations != b.test_perturbations


def test_overlapping_sets_are_rejected() -> None:
    """A perturbation on both sides means the model has seen the answer."""
    with pytest.raises(ValueError, match="train/test perturbations overlap"):
        PerturbationSplitSpec("KOLF2.1J", ["A", "B"], ["C"], ["B"])


def test_fractions_must_leave_training_data() -> None:
    with pytest.raises(ValueError, match="leave something to train on"):
        HeldOutPerturbationSplit(PERTURBATIONS, val_fraction=0.6, test_fraction=0.5)


# ------------------------------------------------- the held-out side named rather than drawn


NOVEL = PERTURBATIONS[:10]


def test_named_held_out_perturbations_are_exactly_the_test_side() -> None:
    """The regime the project actually claims: predict genes no pretraining line perturbs.

    A random tenth of the atlas would mostly be genes the pretraining already saw knocked down
    in another cell line, which is a weaker question than the one geneFlow 2.0 is asked. The 303
    usable novel KOLF2.1J genes are named instead, and must land on the test side intact.
    """
    split = HeldOutPerturbationSplit(PERTURBATIONS, seed=1, held_out=NOVEL).split("KOLF2.1J")
    assert split.test_perturbations == sorted(NOVEL)
    assert not set(split.train_perturbations) & set(NOVEL)
    assert not set(split.val_perturbations) & set(NOVEL)
    assert split.n_perturbations == len(PERTURBATIONS)


def test_a_named_held_out_side_ignores_test_fraction() -> None:
    a = HeldOutPerturbationSplit(PERTURBATIONS, test_fraction=0.5, held_out=NOVEL)
    b = HeldOutPerturbationSplit(PERTURBATIONS, test_fraction=0.1, held_out=NOVEL)
    assert a.split("KOLF2.1J").test_perturbations == b.split("KOLF2.1J").test_perturbations


def test_a_held_out_gene_the_atlas_does_not_have_is_refused() -> None:
    """Silently dropping it would shrink the test set and report the old size."""
    with pytest.raises(ValueError, match="not in the available set"):
        HeldOutPerturbationSplit(PERTURBATIONS, held_out=[*NOVEL, "NOT_A_GENE"])


def test_holding_out_nearly_everything_is_refused() -> None:
    with pytest.raises(ValueError, match="nothing would be left to train on"):
        HeldOutPerturbationSplit(PERTURBATIONS, held_out=PERTURBATIONS)


def test_too_few_perturbations_to_split() -> None:
    with pytest.raises(ValueError, match="at least three"):
        HeldOutPerturbationSplit(["A", "B"])


def test_folds_cover_every_perturbation_exactly_once(
    splitter: HeldOutPerturbationSplit,
) -> None:
    folds = splitter.folds("KOLF2.1J", n_folds=5)
    test_sets = [set(fold.test_perturbations) for fold in folds]
    assert sorted(set().union(*test_sets)) == PERTURBATIONS
    assert sum(len(s) for s in test_sets) == len(PERTURBATIONS)  # disjoint


def test_folds_keep_test_out_of_train(splitter: HeldOutPerturbationSplit) -> None:
    for fold in splitter.folds("KOLF2.1J", n_folds=5):
        assert not set(fold.test_perturbations) & set(fold.train_perturbations)
        assert not set(fold.test_perturbations) & set(fold.val_perturbations)


def test_folds_need_at_least_two(splitter: HeldOutPerturbationSplit) -> None:
    with pytest.raises(ValueError, match="n_folds"):
        splitter.folds("KOLF2.1J", n_folds=1)


# --------------------------------------------------------------------------- batch z-scoring


def _batched(rng: np.random.Generator) -> tuple[np.ndarray, list[str], list[bool]]:
    """Two batches with very different offsets, controls and perturbed cells in each."""
    batch_one = rng.normal(5.0, 1.0, (40, 6))
    batch_two = rng.normal(50.0, 1.0, (40, 6))  # a large batch effect
    counts = np.vstack([batch_one, batch_two]).astype(np.float32)
    batches = ["b1"] * 40 + ["b2"] * 40
    is_control = ([True] * 20 + [False] * 20) * 2
    return counts, batches, is_control


def test_zscoring_removes_the_batch_offset() -> None:
    """The point of the whole step: the batch must stop being the dominant signal."""
    counts, batches, is_control = _batched(np.random.default_rng(0))
    before = abs(counts[:40].mean() - counts[40:].mean())
    z = zscore_against_ntc(counts, batches, is_control)
    after = abs(z[:40].mean() - z[40:].mean())
    assert before > 40.0
    assert after < 0.5


def test_controls_are_centred_on_zero_within_their_batch() -> None:
    counts, batches, is_control = _batched(np.random.default_rng(1))
    z = zscore_against_ntc(counts, batches, is_control)
    controls = np.asarray(is_control)
    assert np.allclose(z[controls][:20].mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(z[controls][:20].std(axis=0), 1.0, atol=1e-3)


def test_a_perturbation_effect_survives_zscoring() -> None:
    """Batch effects cancel; the perturbation must not."""
    rng = np.random.default_rng(2)
    counts, batches, is_control = _batched(rng)
    perturbed = ~np.asarray(is_control)
    counts[perturbed, 0] += 8.0  # a real shift in gene 0
    z = zscore_against_ntc(counts, batches, is_control)
    assert z[perturbed, 0].mean() > 3.0
    assert abs(z[perturbed, 1].mean()) < 1.0


def test_a_batch_without_enough_controls_is_refused() -> None:
    """Scaling by the statistics of three cells would amplify noise, not remove it."""
    counts = np.random.default_rng(3).normal(5.0, 1.0, (30, 4)).astype(np.float32)
    batches = ["b1"] * 15 + ["b2"] * 15
    is_control = [True] * 12 + [False] * 3 + [True] * 3 + [False] * 12
    with pytest.raises(ValueError, match="below min_controls"):
        zscore_against_ntc(counts, batches, is_control)


def test_a_batch_with_no_controls_is_refused() -> None:
    counts = np.random.default_rng(4).normal(5.0, 1.0, (30, 4)).astype(np.float32)
    with pytest.raises(ValueError, match="0 non-targeting control cells"):
        zscore_against_ntc(counts, ["b1"] * 15 + ["b2"] * 15, [True] * 15 + [False] * 15)


def test_label_lengths_must_match_the_cells() -> None:
    counts = np.zeros((10, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="one entry"):
        zscore_against_ntc(counts, ["b1"] * 9, [True] * 10)


def test_constant_genes_do_not_divide_by_zero() -> None:
    counts = np.ones((30, 4), dtype=np.float32)
    z = zscore_against_ntc(counts, ["b1"] * 30, [True] * 15 + [False] * 15)
    assert np.isfinite(z).all()


def test_zscoring_runs_after_normalisation() -> None:
    """The documented order; this just pins that the two compose without blowing up."""
    counts = np.random.default_rng(5).poisson(5.0, (40, 6)).astype(np.float32)
    normalised = normalise_counts(counts)
    z = zscore_against_ntc(normalised, ["b1"] * 40, [True] * 20 + [False] * 20)
    assert z.shape == counts.shape
    assert np.isfinite(z).all()


# --------------------------------------------------------------------------- DEG filter


def test_deg_filter_keeps_only_real_effects() -> None:
    counts = {"A": 42, "B": 9, "C": 10, "D": 0}
    assert filter_by_de_count(["A", "B", "C", "D"], counts, min_degs=10) == ["A", "C"]


def test_deg_filter_drops_unmeasured_perturbations() -> None:
    assert filter_by_de_count(["A", "UNKNOWN"], {"A": 20}, min_degs=10) == ["A"]


def test_deg_threshold_is_selectable() -> None:
    counts = {"A": 42, "B": 9, "C": 10}
    assert filter_by_de_count(["A", "B", "C"], counts, min_degs=5) == ["A", "B", "C"]


# --------------------------------------------------------------------------- loader


def test_loader_refuses_to_recompute_differential_expression(tmp_path) -> None:
    with pytest.raises(ValueError, match="deg_counts"):
        load_kolf21j(tmp_path / "kolf21j.h5ad", min_degs=10)


def test_loader_is_a_stub_until_the_atlas_is_on_disk(tmp_path) -> None:
    """Raw data comes via the corresponding author; nothing here downloads anything."""
    with pytest.raises(NotImplementedError):
        load_kolf21j(tmp_path / "kolf21j.h5ad", min_degs=None)


# --------------------------------------------------------------------------- loading


def test_the_atlas_config_matches_the_surveyed_file() -> None:
    """The cluster copy, not the paper's figures: `gene_target`, `NTC`, csc, one context."""
    spec = specs_from_config(load_config(CONFIGS / "data" / "kolf21j_atlas.yaml"))[0]
    assert spec.obs_keys.target_gene == "gene_target"
    assert spec.control_label == "NTC"
    assert spec.contexts == ["KOLF2.1J"]
    assert spec.path_for("KOLF2.1J").name == "KOLF_Pan_Genome_QC_Filtered.h5ad"
    assert spec.normalisation.units == "zscore"
    assert spec.read.max_cells_per_group == 200


def _atlas_spec(root: Path, **read: object) -> DatasetSpec:
    """The surveyed atlas spec, pointed at a small synthetic stand-in."""
    spec = specs_from_config(load_config(CONFIGS / "data" / "kolf21j_atlas.yaml"))[0]
    return replace(
        spec,
        root=root,
        paths={"KOLF2.1J": Path("kolf.h5ad")},
        read=replace(spec.read, **read),  # type: ignore[arg-type]
        normalisation=replace(spec.normalisation, min_controls_per_batch=5),
    )


def test_the_atlas_loads_into_populations(tmp_path: Path) -> None:
    """End to end on the real spec: csc, NTC controls, batches, z-scored at the end."""
    labels = (["NTC"] * 10 + ["TP53"] * 6 + ["MYC"] * 6) * 2
    write_h5ad(
        tmp_path / "kolf.h5ad",
        labels,
        layout="csc",
        pert_column="gene_target",
        batches=["b1"] * 22 + ["b2"] * 22,
    )
    data = load_population(_atlas_spec(tmp_path, min_cells_per_group=1))
    assert data.cell_lines == ["kolf21j:KOLF2.1J"]
    assert sorted(key.target_gene for key in data.experiments) == ["MYC", "TP53"]
    assert data.control["kolf21j:KOLF2.1J"].shape[0] == 20


def test_fine_tuning_on_some_perturbations_reads_only_those(tmp_path: Path) -> None:
    """The intended workflow: fit on a few knockdowns, predict the rest.

    Asking for a subset must not cost a full pass over 2.66M cells, so the cells of the
    perturbations not asked for are never read. The controls always come: an effect is undefined
    without the context's own controls.
    """
    labels = ["NTC"] * 10 + ["TP53"] * 6 + ["MYC"] * 6 + ["EGFR"] * 6
    write_h5ad(
        tmp_path / "kolf.h5ad",
        labels,
        pert_column="gene_target",
        batches=["b1"] * len(labels),
    )
    spec = _atlas_spec(tmp_path, min_cells_per_group=1)
    obs = read_h5ad_obs(tmp_path / "kolf.h5ad", ["gene_target"])
    budget = GroupBudget(control_key=CONTROL_GROUP)
    rows, _ = plan_rows(obs, spec, "kolf21j:KOLF2.1J", budget, target_genes=["TP53", "MYC"])
    assert len(rows) == 22  # 10 controls + 6 + 6, and none of EGFR's

    data = load_population(spec, target_genes=["TP53", "MYC"])
    assert sorted(key.target_gene for key in data.experiments) == ["MYC", "TP53"]
