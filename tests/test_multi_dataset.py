"""The multi-dataset layer: one interface over datasets that are not shaped alike."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from torch.utils.data import Dataset

from geneflow.data.harmonise import (
    GeneSpacePolicy,
    build_gene_space,
    detect_gene_naming,
)
from geneflow.data.multi import (
    ConcatPerturbationDataset,
    JointSplit,
    MixedUnitsError,
    build_splitter,
    check_units,
    merge_populations,
    sampling_weights,
)
from geneflow.data.preprocessing import align_genes
from geneflow.data.registry import (
    DatasetSpec,
    NormalisationSpec,
    ObsKeys,
    ReadSpec,
    SplitPolicy,
    VarKeys,
    qualify,
    spec_from_config,
    specs_from_config,
    unqualify,
)
from geneflow.data.splits import (
    ContextHeldOutSplit,
    HeldOutPerturbationSplit,
    PerturbationSplitSpec,
    SplitSpec,
)
from geneflow.models.predictor import ExperimentKey, PopulationData
from geneflow.utils.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


# --------------------------------------------------------------------------- gene space


def test_intersection_keeps_only_genes_everyone_measured() -> None:
    space = build_gene_space(
        {"a": ["TP53", "MYC", "EGFR"], "b": ["MYC", "EGFR", "KRAS"]},
        policy=GeneSpacePolicy.INTERSECTION,
    )
    assert space.genes == ["EGFR", "MYC"]


def test_union_keeps_everything_anyone_measured() -> None:
    space = build_gene_space(
        {"a": ["TP53", "MYC"], "b": ["MYC", "KRAS"]}, policy="union"
    )
    assert space.genes == ["KRAS", "MYC", "TP53"]


def test_reference_adopts_one_datasets_panel() -> None:
    space = build_gene_space(
        {"a": ["TP53", "MYC"], "b": ["MYC", "KRAS"]}, policy="reference", reference="b"
    )
    assert space.genes == ["KRAS", "MYC"]


def test_reference_needs_a_dataset_that_exists() -> None:
    with pytest.raises(ValueError, match="not among"):
        build_gene_space({"a": ["MYC"]}, policy="reference", reference="nope")


def test_min_datasets_relaxes_the_intersection() -> None:
    genes = {"a": ["TP53", "MYC"], "b": ["MYC", "KRAS"], "c": ["MYC", "TP53"]}
    assert build_gene_space(genes, policy="union", min_datasets=2).genes == ["MYC", "TP53"]


def test_an_empty_gene_space_is_refused() -> None:
    """Usually symbols against Ensembl IDs, and silent disaster downstream."""
    with pytest.raises(ValueError, match="is empty"):
        build_gene_space({"a": ["TP53"], "b": ["ENSG00000141510"]})


def test_coverage_and_mask_say_what_a_dataset_really_measured() -> None:
    space = build_gene_space({"a": ["TP53", "MYC"], "b": ["MYC", "KRAS"]}, policy="union")
    assert space.coverage("a") == pytest.approx(2 / 3)
    assert space.missing("a") == ["KRAS"]
    assert space.observed_mask("a").tolist() == [False, True, True]


def test_gene_space_summary_is_loggable() -> None:
    space = build_gene_space({"a": ["MYC"], "b": ["MYC"]})
    assert space.summary()["n_genes"] == 1
    assert space.summary()["policy"] == "intersection"


def test_gene_naming_is_detectable() -> None:
    assert detect_gene_naming(["ENSG00000141510"]) == "ensembl"
    assert detect_gene_naming(["TP53", "MYC"]) == "symbol"
    assert detect_gene_naming(["TP53", "ENSG00000141510"]) == "mixed"


# --------------------------------------------------------------------------- align_genes


def test_align_genes_reindexes_onto_the_shared_space() -> None:
    counts = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    out = align_genes(counts, ["TP53", "MYC", "EGFR"], ["MYC", "TP53"])
    assert out.tolist() == [[2.0, 1.0]]


def test_align_genes_fills_what_a_dataset_never_measured() -> None:
    out = align_genes(np.array([[5.0]], dtype=np.float32), ["MYC"], ["MYC", "KRAS"])
    assert out.tolist() == [[5.0, 0.0]]


def test_align_genes_rejects_a_mismatched_gene_list() -> None:
    with pytest.raises(ValueError, match="columns"):
        align_genes(np.zeros((2, 3), dtype=np.float32), ["A", "B"], ["A"])


def test_align_genes_rejects_duplicate_source_genes() -> None:
    with pytest.raises(ValueError, match="repeats a gene"):
        align_genes(np.zeros((2, 2), dtype=np.float32), ["A", "A"], ["A"])


def test_align_genes_handles_no_overlap_at_all() -> None:
    out = align_genes(np.ones((2, 2), dtype=np.float32), ["A", "B"], ["C", "D"], fill=-1.0)
    assert out.tolist() == [[-1.0, -1.0], [-1.0, -1.0]]


# --------------------------------------------------------------------------- dataset specs


def _perturb_seq_spec() -> DatasetSpec:
    return DatasetSpec(
        name="perturb_seq",
        root=Path("data/perturb_seq"),
        paths={"K562": Path("K562.h5ad"), "RPE1": Path("RPE1.h5ad"), "H1": Path("H1.h5ad")},
        obs_keys=ObsKeys(cell_line="cell_line"),
        split=SplitPolicy(strategy="leave_one_line_out"),
    )


def _kolf_spec() -> DatasetSpec:
    return DatasetSpec(
        name="kolf21j",
        root=Path("data/kolf21j"),
        paths={"KOLF2.1J": Path("kolf21j.h5ad")},
        obs_keys=ObsKeys(batch="batch", control_flag="is_ntc"),
        normalisation=NormalisationSpec(zscore_against_ntc=True),
        split=SplitPolicy(strategy="held_out_perturbation"),
    )


def test_contexts_are_namespaced_by_dataset() -> None:
    """Two datasets can both ship a line called K562 after different protocols."""
    assert _kolf_spec().qualified_contexts == ["kolf21j:KOLF2.1J"]
    assert qualify("kolf21j", "KOLF2.1J") == "kolf21j:KOLF2.1J"
    assert qualify("kolf21j", "other:KOLF2.1J") == "other:KOLF2.1J"
    assert unqualify("kolf21j:KOLF2.1J") == ("kolf21j", "KOLF2.1J")


def test_unqualified_context_is_rejected_where_one_is_required() -> None:
    with pytest.raises(ValueError, match="not a qualified context"):
        unqualify("KOLF2.1J")


def test_a_single_context_dataset_cannot_hold_out_a_context() -> None:
    with pytest.raises(ValueError, match="leave nothing to train on"):
        DatasetSpec(
            name="kolf21j",
            root=Path("data"),
            paths={"KOLF2.1J": Path("k.h5ad")},
            split=SplitPolicy(strategy="leave_one_line_out"),
        )


def test_zscoring_without_a_batch_column_is_refused() -> None:
    with pytest.raises(ValueError, match="no batch column"):
        DatasetSpec(
            name="kolf21j",
            root=Path("data"),
            paths={"KOLF2.1J": Path("k.h5ad")},
            normalisation=NormalisationSpec(zscore_against_ntc=True),
            split=SplitPolicy(strategy="held_out_perturbation"),
        )


def test_unknown_split_strategy_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown split strategy"):
        SplitPolicy(strategy="random_cells")


def test_path_lookup_accepts_qualified_and_bare_contexts() -> None:
    spec = _perturb_seq_spec()
    assert spec.path_for("K562") == Path("data/perturb_seq/K562.h5ad")
    assert spec.path_for("perturb_seq:K562") == Path("data/perturb_seq/K562.h5ad")
    with pytest.raises(KeyError, match="no context"):
        spec.path_for("HepG2")


def test_existing_single_dataset_configs_still_load() -> None:
    for name, expected_contexts in (("perturb_seq.yaml", 7), ("kolf21j.yaml", 1)):
        cfg = load_config(CONFIGS / "data" / name)
        specs = specs_from_config(cfg)
        assert len(specs) == 1
        assert len(specs[0].contexts) == expected_contexts


def test_the_kolf_config_carries_its_own_split_and_normalisation() -> None:
    spec = specs_from_config(load_config(CONFIGS / "data" / "kolf21j.yaml"))[0]
    assert spec.split.strategy == "held_out_perturbation"
    assert spec.normalisation.zscore_against_ntc is True
    assert spec.normalisation.units == "zscore"


def test_the_joint_config_loads_both_datasets() -> None:
    cfg = load_config(CONFIGS / "data" / "joint.yaml")
    specs = {spec.name: spec for spec in specs_from_config(cfg)}
    assert sorted(specs) == ["kolf21j", "perturb_seq"]
    assert specs["perturb_seq"].split.strategy == "leave_one_line_out"
    assert specs["kolf21j"].split.strategy == "held_out_perturbation"
    assert len(specs["perturb_seq"].contexts) == 7


def test_a_config_with_no_datasets_is_refused() -> None:
    with pytest.raises(ValueError, match="neither a 'data' block"):
        specs_from_config({"train": {}})


def test_a_dataset_block_needs_a_name() -> None:
    with pytest.raises(ValueError, match="no name"):
        spec_from_config({"root": "data", "path": "x.h5ad"})


# --------------------------------------------------------------------------- units


def test_same_units_join_without_complaint() -> None:
    assert check_units([_perturb_seq_spec()]) == "log1p"


def test_mixed_units_are_refused_by_default() -> None:
    """A z-score and a log1p count are not the same quantity."""
    with pytest.raises(MixedUnitsError, match="different units"):
        check_units([_perturb_seq_spec(), _kolf_spec()])


def test_mixed_units_can_be_allowed_deliberately() -> None:
    assert check_units([_perturb_seq_spec(), _kolf_spec()], allow_mixed=True) == "mixed"


# --------------------------------------------------------------------------- weighting


def test_proportional_weighting_follows_the_sizes() -> None:
    weights = sampling_weights({"big": 900, "small": 100}, scheme="proportional")
    assert weights["big"] == pytest.approx(0.9)


def test_equal_weighting_ignores_the_sizes() -> None:
    weights = sampling_weights({"big": 2_500_000, "small": 10_000}, scheme="equal")
    assert weights["big"] == pytest.approx(0.5)


def test_sqrt_weighting_sits_between_the_two() -> None:
    sizes = {"kolf21j": 2_500_000, "perturb_seq": 250_000}
    weights = sampling_weights(sizes, scheme="sqrt")
    assert 0.5 < weights["kolf21j"] < sampling_weights(sizes, scheme="proportional")["kolf21j"]


def test_weights_always_sum_to_one() -> None:
    for scheme in ("proportional", "equal", "sqrt"):
        weights = sampling_weights({"a": 10, "b": 30, "c": 7}, scheme=scheme)
        assert sum(weights.values()) == pytest.approx(1.0)


def test_explicit_weights_are_normalised() -> None:
    weights = sampling_weights({"a": 1, "b": 1}, scheme="explicit", explicit={"a": 3, "b": 1})
    assert weights["a"] == pytest.approx(0.75)


def test_explicit_weighting_needs_a_weight_for_every_dataset() -> None:
    with pytest.raises(ValueError, match="no explicit weight"):
        sampling_weights({"a": 1, "b": 1}, scheme="explicit", explicit={"a": 1})


def test_unknown_weighting_scheme_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown weighting scheme"):
        sampling_weights({"a": 1}, scheme="vibes")


# --------------------------------------------------------------------------- splitter choice


def test_each_dataset_gets_the_splitter_its_policy_asks_for() -> None:
    assert isinstance(build_splitter(_perturb_seq_spec()), ContextHeldOutSplit)
    splitter = build_splitter(_kolf_spec(), perturbations=[f"G{i}" for i in range(20)])
    assert isinstance(splitter, HeldOutPerturbationSplit)


def test_the_context_splitter_sees_namespaced_lines() -> None:
    splitter = build_splitter(_perturb_seq_spec())
    assert splitter.cell_lines == ["perturb_seq:K562", "perturb_seq:RPE1", "perturb_seq:H1"]


def test_a_perturbation_split_needs_the_perturbations() -> None:
    with pytest.raises(ValueError, match="must be passed in"):
        build_splitter(_kolf_spec())


# --------------------------------------------------------------------------- joint split


def _joint() -> JointSplit:
    return JointSplit(
        per_dataset={
            "perturb_seq": SplitSpec(
                train_lines=["K562", "RPE1"], val_lines=["H1"], test_lines=["HepG2"]
            ),
            "kolf21j": PerturbationSplitSpec(
                cell_line="KOLF2.1J",
                train_perturbations=["A", "B"],
                val_perturbations=["C"],
                test_perturbations=["D"],
            ),
        },
        evaluation_dataset="perturb_seq",
    )


def test_joint_split_keeps_each_datasets_own_strategy() -> None:
    joint = _joint()
    assert joint.train_contexts() == [
        "perturb_seq:K562",
        "perturb_seq:RPE1",
        "kolf21j:KOLF2.1J",
    ]
    assert joint.test_contexts() == ["perturb_seq:HepG2"]
    assert joint.held_out_perturbations() == {"kolf21j": ["D"]}
    joint.check_no_leakage()


def test_a_single_context_dataset_contributes_no_held_out_context() -> None:
    """Its held-out side is a set of genes inside a context the model does train on."""
    joint = _joint()
    assert "kolf21j:KOLF2.1J" in joint.train_contexts()
    assert not any(c.startswith("kolf21j:") for c in joint.test_contexts())


def test_joint_split_catches_a_leaked_context() -> None:
    joint = JointSplit(
        per_dataset={
            "a": SplitSpec(train_lines=["X"], val_lines=[], test_lines=["Y"]),
            "b": SplitSpec(train_lines=["Y"], val_lines=[], test_lines=["Z"]),
        }
    )
    # Namespacing is what keeps these apart: a:Y and b:Y are different populations.
    joint.check_no_leakage()
    same = JointSplit(
        per_dataset={"a": SplitSpec(train_lines=["Y"], val_lines=[], test_lines=["Z"])}
    )
    same.per_dataset["a"].test_lines.append("Y")
    with pytest.raises(ValueError, match="appear in train/val"):
        same.check_no_leakage()


def test_the_evaluation_dataset_must_be_one_of_them() -> None:
    with pytest.raises(ValueError, match="not among the datasets"):
        JointSplit(per_dataset={"a": SplitSpec([], [], [])}, evaluation_dataset="b")


# --------------------------------------------------------------------------- concatenation


class _Dummy(Dataset):
    def __init__(self, n: int, line: str) -> None:
        self.n = n
        self.line = line

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> dict[str, object]:
        return {"index": index, "cell_line": self.line, "target_gene": f"G{index}"}


def _concat() -> ConcatPerturbationDataset:
    return ConcatPerturbationDataset(
        {"perturb_seq": _Dummy(4, "K562"), "kolf21j": _Dummy(6, "KOLF2.1J")}
    )


def test_concatenation_addresses_every_member_item() -> None:
    concat = _concat()
    assert len(concat) == 10
    assert concat.sizes == {"perturb_seq": 4, "kolf21j": 6}


def test_every_item_knows_which_dataset_it_came_from() -> None:
    concat = _concat()
    assert concat[0]["dataset"] == "perturb_seq"
    assert concat[9]["dataset"] == "kolf21j"


def test_items_carry_namespaced_contexts() -> None:
    concat = _concat()
    assert concat[0]["cell_line"] == "perturb_seq:K562"
    assert concat[4]["cell_line"] == "kolf21j:KOLF2.1J"


def test_namespacing_can_be_turned_off() -> None:
    concat = ConcatPerturbationDataset({"a": _Dummy(2, "K562")}, qualify_contexts=False)
    assert concat[0]["cell_line"] == "K562"


def test_indexing_maps_back_to_the_right_member() -> None:
    concat = _concat()
    assert concat.locate(3) == ("perturb_seq", 3)
    assert concat.locate(4) == ("kolf21j", 0)
    assert concat.locate(-1) == ("kolf21j", 5)


def test_out_of_range_indices_are_refused() -> None:
    with pytest.raises(IndexError):
        _concat()[10]


def test_an_empty_member_is_refused() -> None:
    with pytest.raises(ValueError, match="empty"):
        ConcatPerturbationDataset({"a": _Dummy(2, "K562"), "b": _Dummy(0, "RPE1")})


def test_no_members_at_all_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one"):
        ConcatPerturbationDataset({})


def test_sampler_weights_give_each_dataset_its_configured_share() -> None:
    """The point: 6 KOLF items must not simply outvote 4 Perturb-seq items."""
    concat = _concat()
    weights = concat.weighted_sampler_weights(scheme="equal")
    assert len(weights) == 10
    assert weights[:4].sum() == pytest.approx(0.5)
    assert weights[4:].sum() == pytest.approx(0.5)
    assert weights.sum() == pytest.approx(1.0)


def test_sampler_weights_follow_the_scheme() -> None:
    concat = _concat()
    proportional = concat.weighted_sampler_weights(scheme="proportional")
    assert proportional[0] == pytest.approx(proportional[-1])


# --------------------------------------------------------------------------- cluster configs


CLUSTER_CONFIGS = {
    "replogle_2022.yaml": ("replogle_2022", 3, "perturbation", "control", "h5ad"),
    "gse264667.yaml": ("gse264667", 2, "gene", "non-targeting", "h5ad"),
    "kolf21j_atlas.yaml": ("kolf21j", 1, "gene_target", "NTC", "h5ad"),
    "vcc2025_h1.yaml": ("vcc2025", 1, "target_gene", "non-targeting", "h5ad"),
    "vcc2026_contexts.yaml": ("vcc2026", 6, "target_gene", "non-targeting", "h5ad"),
    "xatlas_orion.yaml": ("xatlas_orion", 2, "gene_target", "Non-Targeting", "xatlas_parquet"),
}


@pytest.mark.parametrize("filename", sorted(CLUSTER_CONFIGS))
def test_every_surveyed_dataset_has_a_config(filename: str) -> None:
    """One file per row of the docs/hpc.md table, with that row's own column and label.

    The control label is the value worth pinning: `control`, `non-targeting`, `NTC` and
    `Non-Targeting` all appear in the collection, and getting one wrong produces an empty
    control population rather than an error.
    """
    name, n_contexts, column, control, fmt = CLUSTER_CONFIGS[filename]
    spec = specs_from_config(load_config(CONFIGS / "data" / filename))[0]
    assert spec.name == name
    assert len(spec.contexts) == n_contexts
    assert spec.obs_keys.target_gene == column
    assert spec.control_label == control
    assert spec.format == fmt


def test_the_h1_context_spans_its_three_files() -> None:
    """One context, three files, because they share their 38,176 control cells."""
    spec = specs_from_config(load_config(CONFIGS / "data" / "vcc2025_h1.yaml"))[0]
    files = spec.paths_for("H1")
    assert [f.name for f in files] == [
        "adata_Training.h5ad",
        "adata_Validation.h5ad",
        "adata_Test.h5ad",
    ]
    with pytest.raises(ValueError, match="spans 3 files"):
        spec.path_for("H1")


def test_the_ensembl_indexed_lines_declare_their_symbol_column() -> None:
    """HepG2 and Jurkat index var by Ensembl ID; unresolved, their gene space is empty."""
    spec = specs_from_config(load_config(CONFIGS / "data" / "gse264667.yaml"))[0]
    assert spec.var_keys.index == "ensembl"
    assert spec.var_keys.symbol_column == "gene_name"
    assert spec.var_keys.resolved_column == "gene_name"


def test_symbol_indexed_lines_need_no_translation() -> None:
    spec = specs_from_config(load_config(CONFIGS / "data" / "replogle_2022.yaml"))[0]
    assert spec.var_keys.resolved_column is None


def test_the_big_files_are_capped() -> None:
    """KOLF2.1J at 189 GB and K562 genome-wide at 1.99M cells cannot be read whole."""
    for filename in ("kolf21j_atlas.yaml", "replogle_2022.yaml"):
        spec = specs_from_config(load_config(CONFIGS / "data" / filename))[0]
        assert spec.read.max_cells_per_group is not None
        assert spec.read.control_cap >= spec.read.max_cells_per_group


def test_the_parquet_lines_point_at_their_token_table() -> None:
    """Integer gene tokens mean nothing without the metadata parquet."""
    spec = specs_from_config(load_config(CONFIGS / "data" / "xatlas_orion.yaml"))[0]
    assert spec.var_keys.index == "token_id"
    assert spec.gene_metadata_path is not None
    assert spec.gene_metadata_path.name == "gene_metadata.parquet"


def test_a_token_indexed_dataset_without_its_table_is_refused() -> None:
    with pytest.raises(ValueError, match="gene_metadata"):
        VarKeys(index="token_id")


def test_an_unknown_format_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown format"):
        DatasetSpec(
            name="x",
            root=Path("data"),
            paths={"A": Path("a.loom")},
            format="loom",
            split=SplitPolicy(strategy="held_out_perturbation"),
        )


def test_read_caps_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_cells_per_group"):
        ReadSpec(max_cells_per_group=0)
    with pytest.raises(ValueError, match="chunk_size"):
        ReadSpec(chunk_size=0)


# --------------------------------------------------------------------------- merging


def _population(name: str, genes: list[str], value: float) -> PopulationData:
    width = len(genes)
    return PopulationData(
        control={f"{name}:L": np.full((4, width), value, dtype=np.float32)},
        perturbed={
            ExperimentKey(f"{name}:L", "TP53"): np.full((4, width), value, dtype=np.float32)
        },
        feature_names=list(genes),
    )


def test_merging_keeps_both_datasets_contexts_apart() -> None:
    merged = merge_populations(
        {"a": _population("a", ["MYC", "TP53"], 1.0), "b": _population("b", ["MYC", "TP53"], 2.0)}
    )
    assert merged.cell_lines == ["a:L", "b:L"]
    assert len(merged.experiments) == 2
    assert merged.feature_names == ["MYC", "TP53"]


def test_merging_refuses_mismatched_feature_axes() -> None:
    """Two matrices whose columns mean different genes cannot be one population."""
    with pytest.raises(ValueError, match="do not share a feature axis"):
        merge_populations(
            {"a": _population("a", ["MYC", "TP53"], 1.0), "b": _population("b", ["MYC"], 2.0)}
        )


def test_merging_refuses_mixed_units_unless_asked() -> None:
    populations = {
        "perturb_seq": _population("perturb_seq", ["MYC"], 1.0),
        "kolf21j": _population("kolf21j", ["MYC"], 2.0),
    }
    specs = [_perturb_seq_spec(), _kolf_spec()]
    with pytest.raises(MixedUnitsError):
        merge_populations(populations, specs)
    assert merge_populations(populations, specs, allow_mixed_units=True).n_features == 1


def test_merging_nothing_is_refused() -> None:
    with pytest.raises(ValueError, match="no populations"):
        merge_populations({})
