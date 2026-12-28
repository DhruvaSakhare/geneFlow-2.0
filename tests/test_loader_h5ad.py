"""Reading real files into a :class:`PopulationData`.

The real atlases are on the DTU cluster and nothing here can reach them, so every file in these
tests is a small synthetic ``.h5ad`` built to match one row of the survey in ``docs/hpc.md``:
the Replogle layout (symbols indexed, ``ensembl_id`` alongside, ``perturbation``/``control``),
the GSE264667 layout (Ensembl indexed, ``gene_name`` alongside, ``gene``/``non-targeting``, old
categorical encoding), the KOLF2.1J layout (column-compressed, ``gene_target``/``NTC``, batches)
and the VCC 2025 H1 layout (three files sharing their control cells).

The properties worth pinning are the ones that would otherwise be comments: that the three H1
files' shared controls are counted once, that a cap means the matrix is never read in full, and
that the same cells come back whether the file is csr, csc or dense.
"""

from __future__ import annotations

from pathlib import Path

import anndata
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from geneflow.data.loaders import (
    CONTROL_GROUP,
    GroupBudget,
    assemble_population,
    dataset_feature_axis,
    feature_axis,
    load_population,
    plan_rows,
    read_h5ad_obs,
    read_h5ad_rows,
    read_h5ad_var,
)
from geneflow.data.registry import (
    DatasetSpec,
    NormalisationSpec,
    ObsKeys,
    ReadSpec,
    SplitPolicy,
    VarKeys,
    with_control_cap,
)
from geneflow.models.predictor import ExperimentKey

SYMBOLS = ["TP53", "MYC", "EGFR", "KRAS", "BRCA1"]
ENSEMBL = [f"ENSG{i:011d}" for i in range(len(SYMBOLS))]


# --------------------------------------------------------------------------- synthetic files


def _counts(n_cells: int, n_genes: int, seed: int = 0) -> np.ndarray:
    """Raw counts, as every file on the cluster holds: non-negative integers."""
    return np.random.default_rng(seed).poisson(4.0, (n_cells, n_genes)).astype(np.float32)


def write_h5ad(
    path: Path,
    labels: list[str],
    *,
    barcodes: list[str] | None = None,
    layout: str = "csr",
    var_index: str = "symbol",
    pert_column: str = "perturbation",
    batches: list[str] | None = None,
    seed: int = 0,
    counts: np.ndarray | None = None,
) -> Path:
    """One synthetic Perturb-seq file in the layout a given source uses."""
    n_cells = len(labels)
    x = _counts(n_cells, len(SYMBOLS), seed=seed) if counts is None else counts
    if layout == "csr":
        matrix: object = sp.csr_matrix(x)
    elif layout == "csc":
        matrix = sp.csc_matrix(x)
    else:
        matrix = x

    obs = pd.DataFrame(
        {pert_column: pd.Categorical(labels)},
        index=barcodes or [f"cell{i:04d}" for i in range(n_cells)],
    )
    if batches is not None:
        obs["batch"] = pd.Categorical(batches)

    if var_index == "symbol":
        var = pd.DataFrame({"ensembl_id": ENSEMBL}, index=SYMBOLS)
    else:
        var = pd.DataFrame({"gene_name": SYMBOLS}, index=ENSEMBL)

    anndata.AnnData(X=matrix, obs=obs, var=var).write_h5ad(path)
    return path


def write_legacy_h5ad(path: Path, labels: list[str]) -> Path:
    """A file in the pre-0.8 AnnData layout: categorical codes plus a ``__categories`` group.

    HepG2 and Jurkat are stored this way. Current anndata will not write it, so it is built by
    hand — which is the point, since the loader has to read what is on the cluster rather than
    what this environment would produce.
    """
    categories = sorted(set(labels))
    codes = np.array([categories.index(label) for label in labels], dtype=np.int8)
    counts = _counts(len(labels), len(SYMBOLS), seed=7)

    with h5py.File(path, "w") as handle:
        obs = handle.create_group("obs")
        obs.attrs["_index"] = "_index"
        obs.create_dataset("_index", data=[f"cell{i:04d}".encode() for i in range(len(labels))])
        legacy = obs.create_group("__categories")
        legacy.create_dataset("gene", data=[c.encode() for c in categories])
        column = obs.create_dataset("gene", data=codes)
        column.attrs["categories"] = legacy["gene"].ref

        var = handle.create_group("var")
        var.attrs["_index"] = "_index"
        var.create_dataset("_index", data=[g.encode() for g in ENSEMBL])
        var_legacy = var.create_group("__categories")
        var_legacy.create_dataset("gene_name", data=[s.encode() for s in SYMBOLS])
        var_column = var.create_dataset(
            "gene_name", data=np.arange(len(SYMBOLS), dtype=np.int16)
        )
        var_column.attrs["categories"] = var_legacy["gene_name"].ref

        sparse = sp.csr_matrix(counts)
        group = handle.create_group("X")
        group.attrs["encoding-type"] = "csr_matrix"
        group.attrs["shape"] = np.array(sparse.shape, dtype=np.int64)
        group.create_dataset("data", data=sparse.data.astype(np.float32))
        group.create_dataset("indices", data=sparse.indices.astype(np.int32))
        group.create_dataset("indptr", data=sparse.indptr.astype(np.int64))
    return path


# --------------------------------------------------------------------------- specs


def replogle_spec(root: Path, **read: object) -> DatasetSpec:
    """The Replogle layout: symbols indexed, ``perturbation`` column, ``control`` label."""
    return DatasetSpec(
        name="replogle",
        root=root,
        paths={"K562": Path("k562.h5ad")},
        obs_keys=ObsKeys(target_gene="perturbation", cell_line=None),
        var_keys=VarKeys(index="symbol", ensembl_column="ensembl_id"),
        control_label="control",
        read=ReadSpec(**read),  # type: ignore[arg-type]
        split=SplitPolicy(strategy="held_out_perturbation"),
    )


def h1_spec(root: Path, **read: object) -> DatasetSpec:
    """VCC 2025's H1: one context, three files, the same 38,176 controls in each."""
    return DatasetSpec(
        name="vcc2025",
        root=root,
        paths={
            "H1": (
                Path("train/adata_Training.h5ad"),
                Path("validation/adata_Validation.h5ad"),
                Path("test/adata_Test.h5ad"),
            )
        },
        obs_keys=ObsKeys(target_gene="target_gene", cell_line=None),
        var_keys=VarKeys(index="symbol", ensembl_column="gene_id"),
        control_label="non-targeting",
        read=ReadSpec(**read),  # type: ignore[arg-type]
        split=SplitPolicy(strategy="held_out_perturbation"),
    )


@pytest.fixture
def k562(tmp_path: Path) -> Path:
    """Ten controls and three perturbations of five cells each."""
    labels = ["control"] * 10 + ["TP53"] * 5 + ["MYC"] * 5 + ["EGFR"] * 5
    write_h5ad(tmp_path / "k562.h5ad", labels)
    return tmp_path


# --------------------------------------------------------------------------- obs and var


def test_obs_is_read_without_touching_the_matrix(k562: Path) -> None:
    """The out-of-core premise: obs is cheap, X is not, so planning happens on obs alone."""
    obs = read_h5ad_obs(k562 / "k562.h5ad", ["perturbation"])
    assert list(obs.columns) == ["perturbation"]
    assert len(obs) == 25
    assert obs["perturbation"].iloc[0] == "control"
    assert obs.index[0] == "cell0000"


def test_a_misnamed_obs_column_says_what_the_file_has(k562: Path) -> None:
    with pytest.raises(KeyError, match="no obs column"):
        read_h5ad_obs(k562 / "k562.h5ad", ["target_gene"])


def test_symbols_indexed_var_needs_no_translation(k562: Path) -> None:
    names, keep = feature_axis(k562 / "k562.h5ad", replogle_spec(k562))
    assert names == SYMBOLS
    assert keep.all()


def test_ensembl_indexed_var_is_resolved_to_symbols(tmp_path: Path) -> None:
    """HepG2 and Jurkat index by Ensembl; the shared axis is symbols."""
    write_h5ad(tmp_path / "hepg2.h5ad", ["non-targeting"] * 4, var_index="ensembl",
               pert_column="gene")
    spec = DatasetSpec(
        name="gse264667",
        root=tmp_path,
        paths={"HepG2": Path("hepg2.h5ad")},
        obs_keys=ObsKeys(target_gene="gene", cell_line=None),
        var_keys=VarKeys(index="ensembl", symbol_column="gene_name"),
        control_label="non-targeting",
        split=SplitPolicy(strategy="held_out_perturbation"),
    )
    names, _ = feature_axis(tmp_path / "hepg2.h5ad", spec)
    assert names == SYMBOLS


def test_a_missing_translation_column_is_refused(tmp_path: Path) -> None:
    """Better an exception than a feature axis of Ensembl IDs that intersects nothing."""
    write_h5ad(tmp_path / "hepg2.h5ad", ["non-targeting"] * 4, var_index="ensembl",
               pert_column="gene")
    spec = DatasetSpec(
        name="gse264667",
        root=tmp_path,
        paths={"HepG2": Path("hepg2.h5ad")},
        obs_keys=ObsKeys(target_gene="gene", cell_line=None),
        var_keys=VarKeys(index="ensembl", symbol_column="symbol"),
        control_label="non-targeting",
        split=SplitPolicy(strategy="held_out_perturbation"),
    )
    with pytest.raises(ValueError, match="no column 'symbol'"):
        feature_axis(tmp_path / "hepg2.h5ad", spec)


def test_the_old_categorical_layout_is_readable(tmp_path: Path) -> None:
    """HepG2 and Jurkat store obs and var categoricals as codes plus ``__categories``."""
    write_legacy_h5ad(tmp_path / "jurkat.h5ad", ["non-targeting"] * 6 + ["TP53"] * 6)
    obs = read_h5ad_obs(tmp_path / "jurkat.h5ad", ["gene"])
    assert obs["gene"].tolist() == ["non-targeting"] * 6 + ["TP53"] * 6
    index, columns = read_h5ad_var(tmp_path / "jurkat.h5ad")
    assert index == ENSEMBL
    assert list(columns["gene_name"]) == SYMBOLS


def test_duplicate_symbols_are_collapsed_so_the_width_check_is_real(tmp_path: Path) -> None:
    """Two Ensembl IDs can resolve to one symbol; a repeated feature name is unscoreable."""
    path = tmp_path / "dup.h5ad"
    var = pd.DataFrame({"gene_name": ["TP53", "TP53", "MYC"]}, index=ENSEMBL[:3])
    obs = pd.DataFrame(
        {"gene": pd.Categorical(["non-targeting"] * 4)},
        index=[f"cell{i}" for i in range(4)],
    )
    anndata.AnnData(X=_counts(4, 3), obs=obs, var=var).write_h5ad(path)
    spec = DatasetSpec(
        name="dup",
        root=tmp_path,
        paths={"X": Path("dup.h5ad")},
        obs_keys=ObsKeys(target_gene="gene", cell_line=None),
        var_keys=VarKeys(index="ensembl", symbol_column="gene_name"),
        control_label="non-targeting",
        split=SplitPolicy(strategy="held_out_perturbation"),
    )
    names, keep = feature_axis(path, spec)
    assert names == ["TP53", "MYC"]
    assert keep.tolist() == [True, False, True]
    assert load_population(spec).n_features == 2


# --------------------------------------------------------------------------- reading X


@pytest.mark.parametrize("layout", ["csr", "csc", "dense"])
def test_every_layout_returns_the_same_cells(tmp_path: Path, layout: str) -> None:
    """KOLF2.1J is csc and the rest are not; the loader must not care which."""
    counts = _counts(20, len(SYMBOLS), seed=3)
    path = write_h5ad(
        tmp_path / f"{layout}.h5ad", ["control"] * 20, layout=layout, counts=counts
    )
    rows = np.array([0, 5, 19])
    assert np.allclose(read_h5ad_rows(path, rows), counts[rows])


def test_scattered_rows_are_read_correctly_from_a_row_compressed_file(tmp_path: Path) -> None:
    """The per-row path, taken when the wanted cells span most of the file."""
    counts = _counts(400, len(SYMBOLS), seed=4)
    path = write_h5ad(tmp_path / "wide.h5ad", ["control"] * 400, counts=counts)
    rows = np.arange(0, 400, 97)
    assert np.allclose(read_h5ad_rows(path, rows), counts[rows])


def test_unsorted_rows_are_refused(k562: Path) -> None:
    with pytest.raises(ValueError, match="sorted and unique"):
        read_h5ad_rows(k562 / "k562.h5ad", np.array([3, 1]))


# --------------------------------------------------------------------------- dedup


def test_the_three_h1_files_share_their_controls_and_are_counted_once(tmp_path: Path) -> None:
    """``docs/hpc.md``'s first trap: concatenating the three VCC files triples the controls."""
    controls = [f"ntc{i:04d}" for i in range(12)]
    for name, gene in (
        ("train/adata_Training.h5ad", "TP53"),
        ("validation/adata_Validation.h5ad", "MYC"),
        ("test/adata_Test.h5ad", "EGFR"),
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_h5ad(
            path,
            ["non-targeting"] * 12 + [gene] * 6,
            barcodes=controls + [f"{gene}{i}" for i in range(6)],
            pert_column="target_gene",
        )

    data = load_population(h1_spec(tmp_path))
    assert data.control["vcc2025:H1"].shape[0] == 12  # not 36
    assert sorted(key.target_gene for key in data.experiments) == ["EGFR", "MYC", "TP53"]
    assert all(data.perturbed[key].shape[0] == 6 for key in data.experiments)


def test_dedup_is_a_property_of_the_ledger_not_of_the_file_order() -> None:
    budget = GroupBudget()
    first = budget.admit(["a", "b", "c"], [CONTROL_GROUP] * 3)
    again = budget.admit(["a", "b", "d"], [CONTROL_GROUP] * 3)
    assert first.tolist() == [True, True, True]
    assert again.tolist() == [False, False, True]
    assert budget.filled[CONTROL_GROUP] == 4


@pytest.mark.filterwarnings("ignore:Observation names are not unique")
def test_a_repeated_barcode_within_one_file_is_also_counted_once(tmp_path: Path) -> None:
    write_h5ad(
        tmp_path / "k562.h5ad",
        ["control"] * 4 + ["TP53"] * 4,
        barcodes=["a", "b", "a", "b", "p1", "p2", "p3", "p4"],
    )
    data = load_population(replogle_spec(tmp_path))
    assert data.control["replogle:K562"].shape[0] == 2


# --------------------------------------------------------------------------- caps


def test_a_cap_limits_each_population(k562: Path) -> None:
    data = load_population(replogle_spec(k562, max_cells_per_group=2))
    assert data.control["replogle:K562"].shape[0] == 2
    assert all(matrix.shape[0] == 2 for matrix in data.perturbed.values())


def test_controls_get_their_own_cap(k562: Path) -> None:
    """Every experiment is measured against the controls, so they deserve more cells."""
    data = load_population(
        replogle_spec(k562, max_cells_per_group=2, max_control_cells=8)
    )
    assert data.control["replogle:K562"].shape[0] == 8
    assert all(matrix.shape[0] == 2 for matrix in data.perturbed.values())


def test_the_cap_is_what_avoids_reading_every_cell(k562: Path) -> None:
    """A cap has to show up as fewer rows *planned*, not as rows dropped after reading."""
    spec = replogle_spec(k562, max_cells_per_group=2)
    obs = read_h5ad_obs(k562 / "k562.h5ad", ["perturbation"])
    budget = GroupBudget(max_cells_per_group=2, control_cap=2, control_key=CONTROL_GROUP)
    rows, groups = plan_rows(obs, spec, "replogle:K562", budget)
    assert len(rows) == 8  # 2 controls + 2 per perturbation, out of 25 cells
    assert len(groups) == len(rows)


def test_requesting_a_few_perturbations_reads_only_those(k562: Path) -> None:
    """The fine-tuning path: predict the rest, so do not read the rest."""
    spec = replogle_spec(k562)
    obs = read_h5ad_obs(k562 / "k562.h5ad", ["perturbation"])
    budget = GroupBudget(control_key=CONTROL_GROUP)
    rows, _ = plan_rows(obs, spec, "replogle:K562", budget, target_genes=["TP53"])
    assert len(rows) == 15  # the 10 controls, which every effect needs, plus TP53's five

    data = load_population(spec, target_genes=["TP53"])
    assert [key.target_gene for key in data.experiments] == ["TP53"]


def test_a_full_budget_knows_it_can_stop(k562: Path) -> None:
    """What lets a 189 GB file be abandoned part-read once the wanted populations are full."""
    budget = GroupBudget(max_cells_per_group=2, control_key=CONTROL_GROUP)
    wanted = [CONTROL_GROUP, ExperimentKey("replogle:K562", "TP53")]
    assert not budget.satisfied(wanted)
    budget.admit(["a", "b"], [CONTROL_GROUP] * 2)
    budget.admit(["c", "d"], [wanted[1]] * 2)
    assert budget.satisfied(wanted)


def test_an_uncapped_budget_is_never_satisfied() -> None:
    """With no cap there is always another cell worth having, so nothing may be skipped."""
    budget = GroupBudget()
    budget.admit(["a"], [CONTROL_GROUP])
    assert not budget.satisfied([CONTROL_GROUP])


def test_a_shuffled_sample_still_respects_the_cap(k562: Path) -> None:
    capped = load_population(replogle_spec(k562, max_cells_per_group=3), shuffle_seed=0)
    assert all(matrix.shape[0] == 3 for matrix in capped.perturbed.values())


def test_thin_populations_are_dropped(tmp_path: Path) -> None:
    write_h5ad(tmp_path / "k562.h5ad", ["control"] * 6 + ["TP53"] * 5 + ["MYC"] * 1)
    data = load_population(replogle_spec(tmp_path, min_cells_per_group=3))
    assert [key.target_gene for key in data.experiments] == ["TP53"]


# --------------------------------------------------------------------------- assembly


def test_the_population_is_keyed_and_namespaced_per_the_registry(k562: Path) -> None:
    data = load_population(replogle_spec(k562))
    assert data.cell_lines == ["replogle:K562"]
    assert ExperimentKey("replogle:K562", "TP53") in data.perturbed
    assert data.feature_names == SYMBOLS
    assert data.n_features == len(SYMBOLS)


def test_counts_are_normalised_as_the_spec_says(k562: Path) -> None:
    """Everything on disk is raw counts, so the loader normalises rather than assuming."""
    raw = load_population(
        DatasetSpec(
            name="replogle",
            root=k562,
            paths={"K562": Path("k562.h5ad")},
            obs_keys=ObsKeys(target_gene="perturbation", cell_line=None),
            var_keys=VarKeys(index="symbol", ensembl_column="ensembl_id"),
            control_label="control",
            normalisation=NormalisationSpec(log1p=False, target_sum=1.0),
            split=SplitPolicy(strategy="held_out_perturbation"),
        )
    )
    assert np.allclose(raw.control["replogle:K562"].sum(axis=1), 1.0, atol=1e-5)

    logged = load_population(replogle_spec(k562))
    assert logged.control["replogle:K562"].max() < 12.0  # log1p of a 1e4-normalised count


def test_chunking_does_not_change_the_result(k562: Path) -> None:
    """Library-size normalisation is per cell, so a chunk boundary must be invisible."""
    one = load_population(replogle_spec(k562, chunk_size=1))
    many = load_population(replogle_spec(k562, chunk_size=10_000))
    assert np.allclose(one.control["replogle:K562"], many.control["replogle:K562"])
    for key in one.experiments:
        assert np.allclose(one.perturbed[key], many.perturbed[key])


def test_a_shared_gene_space_reindexes_the_matrices(k562: Path) -> None:
    space = ["MYC", "TP53", "NOTMEASURED"]
    data = load_population(replogle_spec(k562), gene_space=space)
    assert data.feature_names == space
    assert data.n_features == 3
    assert np.allclose(data.control["replogle:K562"][:, 2], 0.0)  # filled, not observed


def test_perturbed_cells_without_controls_are_refused(tmp_path: Path) -> None:
    """A wrong control label is the one mistake that produces numbers rather than an error."""
    write_h5ad(tmp_path / "k562.h5ad", ["TP53"] * 5 + ["MYC"] * 5)
    with pytest.raises(ValueError, match="no control cells"):
        load_population(replogle_spec(tmp_path))


def test_a_missing_file_says_where_the_real_one_lives(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="work3"):
        load_population(replogle_spec(tmp_path))


def test_a_parquet_dataset_is_sent_to_the_other_backend(tmp_path: Path) -> None:
    spec = DatasetSpec(
        name="xatlas",
        root=tmp_path,
        paths={"HCT116": Path("HCT116_000.parquet")},
        format="xatlas_parquet",
        obs_keys=ObsKeys(target_gene="gene_target", cell_line=None),
        var_keys=VarKeys(index="token_id", gene_metadata=Path("gene_metadata.parquet")),
        control_label="Non-Targeting",
        split=SplitPolicy(strategy="held_out_perturbation"),
    )
    with pytest.raises(ValueError, match="geneflow.data.xatlas"):
        load_population(spec)


# --------------------------------------------------------------------------- z-scoring


def _kolf_spec(root: Path, **read: object) -> DatasetSpec:
    return DatasetSpec(
        name="kolf21j",
        root=root,
        paths={"KOLF2.1J": Path("kolf.h5ad")},
        obs_keys=ObsKeys(target_gene="gene_target", cell_line=None, batch="batch"),
        var_keys=VarKeys(index="symbol", ensembl_column="gene_ids"),
        control_label="NTC",
        normalisation=NormalisationSpec(zscore_against_ntc=True, min_controls_per_batch=5),
        read=ReadSpec(**read),  # type: ignore[arg-type]
        split=SplitPolicy(strategy="held_out_perturbation"),
    )


def test_kolf_cells_are_zscored_against_their_own_batchs_controls(tmp_path: Path) -> None:
    """The atlas's own batch handling, applied per context rather than per chunk."""
    labels = (["NTC"] * 10 + ["TP53"] * 6) * 2
    batches = ["b1"] * 16 + ["b2"] * 16
    write_h5ad(
        tmp_path / "kolf.h5ad",
        labels,
        layout="csc",
        pert_column="gene_target",
        batches=batches,
    )
    data = load_population(_kolf_spec(tmp_path))
    controls = data.control["kolf21j:KOLF2.1J"]
    assert controls.shape[0] == 20
    # Pooled over both batches the controls still centre on zero, because each batch's own
    # controls defined that batch's zero.
    assert np.allclose(controls.mean(axis=0), 0.0, atol=0.3)


def test_zscoring_across_chunks_uses_the_whole_batchs_controls(tmp_path: Path) -> None:
    """Chunk-local statistics would z-score each chunk against whatever landed in it."""
    labels = ["NTC"] * 12 + ["TP53"] * 8
    write_h5ad(
        tmp_path / "kolf.h5ad",
        labels,
        pert_column="gene_target",
        batches=["b1"] * 20,
    )
    one = load_population(_kolf_spec(tmp_path, chunk_size=2))
    many = load_population(_kolf_spec(tmp_path, chunk_size=1_000))
    assert np.allclose(one.control["kolf21j:KOLF2.1J"], many.control["kolf21j:KOLF2.1J"])


def test_too_few_controls_in_a_batch_is_refused(tmp_path: Path) -> None:
    """A cap can starve a batch of the controls its statistics need; better loud than scaled."""
    write_h5ad(
        tmp_path / "kolf.h5ad",
        ["NTC"] * 12 + ["TP53"] * 8,
        pert_column="gene_target",
        batches=["b1"] * 20,
    )
    with pytest.raises(ValueError, match="below min_controls"):
        load_population(_kolf_spec(tmp_path, max_control_cells=3))


# --------------------------------------------------------------------------- odds and ends


def test_the_feature_axis_can_be_read_without_the_matrices(k562: Path) -> None:
    """Building a shared gene space must not require opening eleven matrices."""
    assert dataset_feature_axis(replogle_spec(k562)) == SYMBOLS


def test_assembly_consumes_any_obs_x_iterator(tmp_path: Path) -> None:
    """The contract the X-Atlas parquet reader fills: an (obs, X) stream, nothing h5ad-specific."""
    spec = replogle_spec(tmp_path)
    obs = pd.DataFrame(
        {"perturbation": ["control", "control", "TP53", "TP53"]},
        index=["a", "b", "c", "d"],
    )
    x = np.ones((4, len(SYMBOLS)), dtype=np.float32)
    chunks = [(obs.iloc[:2], x[:2]), (obs.iloc[2:], x[2:])]
    control, perturbed, batches = assemble_population(
        chunks, spec, "replogle:K562", feature_names=SYMBOLS
    )
    assert control.shape == (2, len(SYMBOLS))
    assert perturbed[ExperimentKey("replogle:K562", "TP53")].shape == (2, len(SYMBOLS))
    assert batches[CONTROL_GROUP] == ["all", "all"]


def test_assembly_applies_the_budget_to_an_unplanned_stream(tmp_path: Path) -> None:
    """A parquet stream cannot be planned from obs first, so dedup has to work on the stream."""
    spec = replogle_spec(tmp_path)
    obs = pd.DataFrame({"perturbation": ["control"] * 4}, index=["a", "b", "a", "c"])
    chunks = [(obs, np.ones((4, len(SYMBOLS)), dtype=np.float32))]
    control, _, _ = assemble_population(
        chunks,
        spec,
        "replogle:K562",
        feature_names=SYMBOLS,
        budget=GroupBudget(control_key=CONTROL_GROUP),
    )
    assert control.shape[0] == 3  # 'a' once


def test_assembly_rejects_a_chunk_whose_width_is_wrong(tmp_path: Path) -> None:
    spec = replogle_spec(tmp_path)
    obs = pd.DataFrame({"perturbation": ["control"]}, index=["a"])
    with pytest.raises(ValueError, match="feature names"):
        assemble_population(
            [(obs, np.ones((1, 3), dtype=np.float32))],
            spec,
            "replogle:K562",
            feature_names=SYMBOLS,
        )


def test_a_positionally_indexed_stream_cannot_be_deduplicated_silently(tmp_path: Path) -> None:
    """The X-Atlas reader resets its index per chunk; cell 0 of each is not the same cell."""
    spec = replogle_spec(tmp_path)
    obs = pd.DataFrame({"perturbation": ["control"] * 3})  # RangeIndex
    chunks = [(obs, np.ones((3, len(SYMBOLS)), dtype=np.float32))]
    with pytest.raises(ValueError, match="indexed by position"):
        assemble_population(
            chunks,
            spec,
            "replogle:K562",
            feature_names=SYMBOLS,
            budget=GroupBudget(control_key=CONTROL_GROUP),
        )


def test_a_barcode_column_is_used_when_the_index_is_positional(tmp_path: Path) -> None:
    spec = replogle_spec(tmp_path)
    obs = pd.DataFrame(
        {"perturbation": ["control"] * 4, "cell_barcode": ["a", "b", "a", "c"]}
    )
    control, _, _ = assemble_population(
        [(obs, np.ones((4, len(SYMBOLS)), dtype=np.float32))],
        spec,
        "replogle:K562",
        feature_names=SYMBOLS,
        budget=GroupBudget(control_key=CONTROL_GROUP),
        barcode_column="cell_barcode",
    )
    assert control.shape[0] == 3


def test_a_column_compressed_file_is_swept_once_however_it_is_chunked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chunking the read of a csc file would sweep all 37,567 columns once per chunk.

    The chunk size is a memory knob for the assembly, not a number of passes over the file, so
    a small chunk size must not multiply the reads.
    """
    import geneflow.data.loaders as module

    counts = _counts(40, len(SYMBOLS), seed=11)
    path = write_h5ad(
        tmp_path / "kolf.h5ad", ["NTC"] * 40, layout="csc", counts=counts,
        pert_column="gene_target",
    )
    reads: list[int] = []
    original = module.read_h5ad_rows

    def counting(file_path, rows):  # type: ignore[no-untyped-def]
        reads.append(len(rows))
        return original(file_path, rows)

    monkeypatch.setattr(module, "read_h5ad_rows", counting)
    obs = read_h5ad_obs(path, ["gene_target"])
    chunks = list(
        module.iter_h5ad_chunks(path, np.arange(40), obs, chunk_size=5)
    )
    assert len(chunks) == 8  # chunked for the assembly
    assert reads == [40]  # read in one sweep
    assert np.allclose(np.vstack([x for _, x in chunks]), counts)


def test_a_requested_control_cap_beats_the_config(k562: Path) -> None:
    """The caller's cap wins, because the config's binds before the caller can be heard.

    `ReadSpec.control_cap` decides how many control cells are read at all, so a cap applied to the
    matrix that comes back can only shrink it: asking for more than the config allows was silently
    a no-op, which is why H1's detection ran on 10,000 control cells while the job asked for
    20,000. Pins the direction that was broken -- asking for MORE -- not just that the value lands.
    """
    spec = DatasetSpec(
        name="k562",
        root=k562.parent,
        paths={"K562": k562.name},
        format="h5ad",
        obs_keys=ObsKeys(target_gene="target_gene"),
        var_keys=VarKeys(index="symbol"),
        read=ReadSpec(max_cells_per_group=5, max_control_cells=10),
        control_label=CONTROL_GROUP,
        normalisation=NormalisationSpec(),
        split=SplitPolicy(strategy="held_out_perturbation"),
    )

    raised = with_control_cap([spec], 20)
    assert raised[0].read.max_control_cells == 20
    assert raised[0].read.control_cap == 20
    assert raised[0].read.max_cells_per_group == 5, "only the control cap moves"

    lowered = with_control_cap([spec], 3)
    assert lowered[0].read.control_cap == 3

    assert with_control_cap([spec], None)[0].read.control_cap == 10
    assert spec.read.max_control_cells == 10, "the frozen original is untouched"
