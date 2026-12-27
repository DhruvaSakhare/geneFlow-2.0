"""``build_dataloaders``: files on disk to batches of latent pairs.

The real atlases are on the DTU cluster and nothing here can reach them, so every file is a small
synthetic ``.h5ad`` — the same approach as ``tests/test_loader_h5ad.py``, one layer up: there the
question is whether a file becomes the right ``PopulationData``, here it is whether a
``PopulationData`` becomes the right loaders.

What these tests exist to catch, in order of how quietly they would otherwise go wrong:

* **The latent basis is shared across the two training stages.** Pretraining fits PCA on the
  seven public lines and fine-tuning must *reuse* that basis, not fit a second one on KOLF2.1J.
  Two PCAs fitted on two datasets are two unrelated coordinate systems, and a pretrained velocity
  field loaded into the second one describes a space that no longer exists. Nothing crashes; the
  run is simply meaningless. So: the basis is cached, the second run does not refit, and a basis
  over a different panel is refused rather than silently replaced.
* **Nothing is fitted on held-out data.** Asserted directly, by capturing the matrix the encoder
  is fitted on and checking it against the held-out line's own cells.
* **Each side holds the units the split says and no others** — lines for a line split,
  perturbations for a perturbation split.
* **Shapes, dtypes and determinism**, which is the part a training run notices immediately.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anndata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from geneflow.data.loaders import (
    _basis_dir,
    build_dataloaders,
    latent_basis_path,
    load_population,
)
from geneflow.data.registry import specs_from_config
from geneflow.data.splits import PerturbationSplitSpec, SplitSpec
from geneflow.encoders.pca import PCAEncoder
from geneflow.utils.config import Config

GENES = [f"GENE{i}" for i in range(12)]
CONTROL = "non-targeting"
LATENT_DIM = 4
N_CONTROL = 30
N_PER_PERTURBATION = 8


# --------------------------------------------------------------------------- synthetic files


def write_context(path: Path, perturbations: list[str], seed: int) -> Path:
    """One context's ``.h5ad``: raw counts, a target-gene column, symbols in ``var``."""
    labels = [CONTROL] * N_CONTROL
    for gene in perturbations:
        labels += [gene] * N_PER_PERTURBATION
    counts = np.random.default_rng(seed).poisson(4.0, (len(labels), len(GENES))).astype(np.float32)
    obs = pd.DataFrame(
        {"target_gene": pd.Categorical(labels)},
        index=[f"{path.stem}_cell{i:04d}" for i in range(len(labels))],
    )
    anndata.AnnData(
        X=sp.csr_matrix(counts),
        obs=obs,
        var=pd.DataFrame(index=pd.Index(GENES)),
    ).write_h5ad(path)
    return path


@pytest.fixture
def lines_root(tmp_path: Path) -> Path:
    """Four public-style cell lines sharing one gene list."""
    root = tmp_path / "public"
    root.mkdir()
    for i, line in enumerate(["A", "B", "C", "D"]):
        write_context(root / f"{line}.h5ad", ["G1", "G2", "G3"], seed=i)
    return root


@pytest.fixture
def atlas_root(tmp_path: Path) -> Path:
    """One single-context atlas, standing in for KOLF2.1J, on the same gene list."""
    root = tmp_path / "atlas"
    root.mkdir()
    write_context(root / "atlas.h5ad", ["G1", "G2", "G3", "G4", "G5"], seed=9)
    return root


def lines_config(root: Path, basis: Path, **overrides: Any) -> Config:
    data: dict[str, Any] = {
        "name": "pubs",
        "root": str(root),
        "control_label": CONTROL,
        "cell_lines": {line: {"path": f"{line}.h5ad"} for line in ["A", "B", "C", "D"]},
        "obs_keys": {"target_gene": "target_gene", "cell_line": None},
        "preprocessing": {"target_sum": 1.0e4, "log1p": True},
        "latents": {"basis": str(basis), "key": "auto"},
    }
    data["preprocessing"].update(overrides.pop("preprocessing", {}))
    return _config(data, **overrides)


def atlas_config(root: Path, basis: Path, **overrides: Any) -> Config:
    data: dict[str, Any] = {
        "name": "atlas",
        "root": str(root),
        "path": "atlas.h5ad",
        "cell_line": "KOLF2.1J",
        "control_label": CONTROL,
        "obs_keys": {"target_gene": "target_gene"},
        "preprocessing": {"target_sum": 1.0e4, "log1p": True},
        "latents": {"basis": str(basis), "key": "auto"},
    }
    data["preprocessing"].update(overrides.pop("preprocessing", {}))
    return _config(data, **overrides)


def _config(data: dict[str, Any], **overrides: Any) -> Config:
    return Config(
        {
            "data": data,
            "model": {
                "latent_space": {
                    "kind": "pca",
                    "pca": {"latent_dim": overrides.pop("latent_dim", LATENT_DIM), "whiten": True},
                }
            },
            "train": {
                "batch_size": overrides.pop("batch_size", 8),
                "num_workers": 0,
                "seed": overrides.pop("seed", 0),
            },
            "split": {"seed": 0},
            **overrides,
        }
    )


LINE_SPLIT = SplitSpec(train_lines=["A", "B"], val_lines=["C"], test_lines=["D"])
PERTURBATION_SPLIT = PerturbationSplitSpec(
    cell_line="KOLF2.1J",
    train_perturbations=["G1", "G2", "G3"],
    val_perturbations=["G4"],
    test_perturbations=["G5"],
)


def units_of(loader: Any) -> tuple[set[str], set[str]]:
    """The contexts and target genes a loader's dataset actually covers."""
    dataset = loader.dataset
    return (
        set(dataset.cell_lines),
        {gene for _, gene in dataset.experiments},
    )


# --------------------------------------------------------------------------- the line split


def test_line_split_gives_each_side_its_own_contexts(lines_root: Path, tmp_path: Path) -> None:
    loaders = build_dataloaders(
        lines_config(lines_root, tmp_path / "basis"), LINE_SPLIT
    )
    assert sorted(loaders) == ["test", "train", "val"]
    assert units_of(loaders["train"])[0] == {"pubs:A", "pubs:B"}
    assert units_of(loaders["val"])[0] == {"pubs:C"}
    assert units_of(loaders["test"])[0] == {"pubs:D"}


def test_a_held_out_line_appears_in_no_other_loader(lines_root: Path, tmp_path: Path) -> None:
    """The one failure that invalidates the whole claim without crashing anything."""
    loaders = build_dataloaders(lines_config(lines_root, tmp_path / "basis"), LINE_SPLIT)
    trained_on = units_of(loaders["train"])[0] | units_of(loaders["val"])[0]
    assert not trained_on & units_of(loaders["test"])[0]


def test_held_out_genes_are_kept_out_of_train_and_val(lines_root: Path, tmp_path: Path) -> None:
    split = SplitSpec(
        train_lines=["A", "B"], val_lines=["C"], test_lines=["D"], held_out_genes=["G2"]
    )
    loaders = build_dataloaders(lines_config(lines_root, tmp_path / "basis"), split)
    assert units_of(loaders["train"])[1] == {"G1", "G3"}
    assert units_of(loaders["val"])[1] == {"G1", "G3"}
    # The held-out line is held out whole, so its own G2 is still there to be scored.
    assert units_of(loaders["test"])[1] == {"G1", "G2", "G3"}


def test_unknown_contexts_are_refused(lines_root: Path, tmp_path: Path) -> None:
    split = SplitSpec(train_lines=["A"], val_lines=["C"], test_lines=["NOPE"])
    with pytest.raises(KeyError, match="NOPE"):
        build_dataloaders(lines_config(lines_root, tmp_path / "basis"), split)


# --------------------------------------------------------------------- the perturbation split


def test_perturbation_split_shares_the_context_and_splits_the_genes(
    atlas_root: Path, tmp_path: Path
) -> None:
    loaders = build_dataloaders(
        atlas_config(atlas_root, tmp_path / "basis"), PERTURBATION_SPLIT
    )
    for name in ("train", "val", "test"):
        assert units_of(loaders[name])[0] == {"atlas:KOLF2.1J"}
    assert units_of(loaders["train"])[1] == {"G1", "G2", "G3"}
    assert units_of(loaders["val"])[1] == {"G4"}
    assert units_of(loaders["test"])[1] == {"G5"}


def test_held_out_perturbations_are_in_no_training_batch(
    atlas_root: Path, tmp_path: Path
) -> None:
    loaders = build_dataloaders(
        atlas_config(atlas_root, tmp_path / "basis"), PERTURBATION_SPLIT
    )
    seen = {gene for batch in loaders["train"] for gene in batch.target_gene}
    assert seen == {"G1", "G2", "G3"}


# --------------------------------------------------------------------------- batches


def test_batches_have_the_shapes_and_dtypes_the_trainer_expects(
    lines_root: Path, tmp_path: Path
) -> None:
    import torch

    loaders = build_dataloaders(lines_config(lines_root, tmp_path / "basis"), LINE_SPLIT)
    batch = next(iter(loaders["train"]))
    assert batch.z_control.shape == (8, LATENT_DIM)
    assert batch.z_perturbed.shape == (8, LATENT_DIM)
    assert batch.z_control.dtype is torch.float32
    assert len(batch.cell_line) == len(batch.target_gene) == 8
    assert set(batch.cell_line) <= {"pubs:A", "pubs:B"}


def test_every_training_pair_is_served_once_per_epoch(
    lines_root: Path, tmp_path: Path
) -> None:
    loaders = build_dataloaders(lines_config(lines_root, tmp_path / "basis"), LINE_SPLIT)
    served = sum(len(batch) for batch in loaders["train"])
    assert served == len(loaders["train"].dataset) == 2 * 3 * N_PER_PERTURBATION


def test_the_same_seed_gives_the_same_batches(lines_root: Path, tmp_path: Path) -> None:
    import torch

    def first_batch(seed: int, basis: str) -> Any:
        config = lines_config(lines_root, tmp_path / basis, seed=seed)
        return next(iter(build_dataloaders(config, LINE_SPLIT)["train"]))

    a = first_batch(0, "basis_a")
    b = first_batch(0, "basis_b")
    c = first_batch(1, "basis_c")

    assert a.target_gene == b.target_gene
    assert torch.allclose(a.z_control, b.z_control)
    assert torch.allclose(a.z_perturbed, b.z_perturbed)
    assert (a.target_gene, a.cell_line) != (c.target_gene, c.cell_line) or not torch.allclose(
        a.z_control, c.z_control
    )


# --------------------------------------------------------------------------- the latent basis


def test_the_basis_path_is_per_latent_space_not_per_dataset(
    lines_root: Path, tmp_path: Path
) -> None:
    config = lines_config(lines_root, tmp_path / "basis")
    assert latent_basis_path(config) == tmp_path / "basis" / "X_pca.npz"

    config["model"]["latent_space"]["kind"] = "vae"
    config["model"]["latent_space"]["vae"] = {"latent_dim": LATENT_DIM}
    assert latent_basis_path(config) == tmp_path / "basis" / "X_vae.pt"


def test_datasets_naming_different_basis_directories_are_refused(tmp_path: Path) -> None:
    """Declaring two basis directories is the two-spaces bug, written into the config."""
    config = Config(
        {
            "datasets": {
                "pubs": {"data": {"name": "pubs", "latents": {"basis": str(tmp_path / "one")}}},
                "atlas": {"data": {"name": "atlas", "latents": {"basis": str(tmp_path / "two")}}},
            }
        }
    )
    with pytest.raises(ValueError, match="different latents.basis"):
        _basis_dir(config)


def test_the_basis_is_fitted_once_and_cached(lines_root: Path, tmp_path: Path) -> None:
    basis = tmp_path / "basis"
    config = lines_config(lines_root, basis)
    calls: list[int] = []
    original = PCAEncoder.fit

    def counting_fit(self: PCAEncoder, counts: np.ndarray, gene_names: list[str]) -> PCAEncoder:
        calls.append(counts.shape[0])
        return original(self, counts, gene_names)

    PCAEncoder.fit = counting_fit  # type: ignore[method-assign]
    try:
        build_dataloaders(config, LINE_SPLIT)
        assert len(calls) == 1
        assert (basis / "X_pca.npz").exists()
        build_dataloaders(config, LINE_SPLIT)
        assert len(calls) == 1, "a second run re-fitted a basis it should have reused"
    finally:
        PCAEncoder.fit = original  # type: ignore[method-assign]


def test_the_two_stages_share_one_latent_basis(
    lines_root: Path, atlas_root: Path, tmp_path: Path
) -> None:
    """Stage two must *reuse* stage one's basis, not fit its own on KOLF2.1J.

    This is the property the whole two-stage regime rests on: the fine-tuned checkpoint is
    stage one's weights continued, and those weights describe stage one's coordinates.
    """
    basis = tmp_path / "basis"
    build_dataloaders(lines_config(lines_root, basis), LINE_SPLIT)
    written = np.load(basis / "X_pca.npz", allow_pickle=False)
    components = written["components"].copy()
    mean = written["mean"].copy()

    refits: list[int] = []
    original = PCAEncoder.fit

    def refusing_fit(self: PCAEncoder, counts: np.ndarray, gene_names: list[str]) -> PCAEncoder:
        refits.append(counts.shape[0])
        return original(self, counts, gene_names)

    PCAEncoder.fit = refusing_fit  # type: ignore[method-assign]
    try:
        loaders = build_dataloaders(atlas_config(atlas_root, basis), PERTURBATION_SPLIT)
    finally:
        PCAEncoder.fit = original  # type: ignore[method-assign]

    assert refits == [], "the fine-tuning stage fitted a second, differently rotated basis"
    after = np.load(basis / "X_pca.npz", allow_pickle=False)
    assert np.array_equal(after["components"], components)
    assert np.array_equal(after["mean"], mean)

    # And the stage-two latents really are that basis applied to stage-two cells.
    encoder = PCAEncoder(latent_dim=LATENT_DIM)
    encoder.load_weights(basis / "X_pca.npz")
    population = load_population(
        specs_from_config(atlas_config(atlas_root, basis))[0],
        contexts=["KOLF2.1J"],
        target_genes=["G1"],
        gene_space=GENES,
    )
    expected = encoder.encode(population.control["atlas:KOLF2.1J"], GENES)
    served = loaders["train"].dataset.latents
    assert any(np.allclose(expected[0], row, atol=1e-5) for row in served)


def test_a_cached_basis_over_another_panel_is_refused(
    lines_root: Path, tmp_path: Path
) -> None:
    """Reusing a basis fitted over different genes would read the columns as genes they are not."""
    basis = tmp_path / "basis"
    build_dataloaders(lines_config(lines_root, basis), LINE_SPLIT)
    narrowed = lines_config(
        lines_root, basis, preprocessing={"n_highly_variable": 6}
    )
    with pytest.raises(ValueError, match="cached latent basis"):
        build_dataloaders(narrowed, LINE_SPLIT)


def test_the_basis_is_fitted_on_the_training_side_only(
    lines_root: Path, tmp_path: Path
) -> None:
    """A direct check, not a comment: the held-out line's cells are not in the fitted matrix.

    Fitting PCA on the held-out context leaks exactly the thing the project claims to predict —
    an unseen context — and it leaks it invisibly, since the loss would simply be a little lower.
    """
    basis = tmp_path / "basis"
    config = lines_config(lines_root, basis)
    captured: list[np.ndarray] = []
    original = PCAEncoder.fit

    def capturing_fit(self: PCAEncoder, counts: np.ndarray, gene_names: list[str]) -> PCAEncoder:
        captured.append(np.array(counts, copy=True))
        return original(self, counts, gene_names)

    PCAEncoder.fit = capturing_fit  # type: ignore[method-assign]
    try:
        build_dataloaders(config, LINE_SPLIT)
    finally:
        PCAEncoder.fit = original  # type: ignore[method-assign]

    assert len(captured) == 1
    fitted = captured[0]
    per_line = N_CONTROL + 3 * N_PER_PERTURBATION
    assert fitted.shape == (2 * per_line, len(GENES)), "more cells than the two training lines"

    spec = specs_from_config(config)[0]
    fitted_rows = {row.tobytes() for row in fitted}
    for line in ("C", "D"):  # the validation line and the held-out line
        population = load_population(spec, contexts=[line], gene_space=GENES)
        held_out = np.vstack(
            [population.control[f"pubs:{line}"], *population.perturbed.values()]
        ).astype(np.float32)
        assert not fitted_rows & {row.tobytes() for row in held_out}


def test_the_staging_code_can_build_its_own_loaders(lines_root: Path, tmp_path: Path) -> None:
    """The seam closes at the consumer: ``stages.default_loaders`` calls this and gets loaders.

    Worth asserting here rather than only in ``test_stages.py``, which injects its loaders: the
    stage code resolves the fold itself, so the line names it produces have to be names this
    module can match against the dataset's namespaced contexts.
    """
    from geneflow.training.stages import default_loaders

    config = lines_config(lines_root, tmp_path / "basis")
    config["stages"] = {
        "pretrain": {"datasets": ["pubs"], "cell_lines": ["A", "B", "C", "D"]}
    }
    config["split"] = {"n_val_lines": 1, "held_out_line": "D", "seed": 0}

    loaders = default_loaders(config, "pretrain")
    assert sorted(loaders) == ["test", "train", "val"]
    assert units_of(loaders["test"])[0] == {"pubs:D"}
    assert not units_of(loaders["train"])[0] & {"pubs:D"}


def test_the_panel_is_selected_on_the_training_side_only(
    lines_root: Path, tmp_path: Path
) -> None:
    """The gene panel is a fit too, so it is chosen without the held-out line."""
    from geneflow.data import preprocessing

    seen: list[int] = []
    original = preprocessing.select_genes

    def spying_select(matrix: Any, *args: Any, **kwargs: Any) -> list[str]:
        seen.append(np.asarray(matrix).shape[0])
        return original(matrix, *args, **kwargs)

    import geneflow.data.loaders as loaders_module

    loaders_module.select_genes = spying_select  # type: ignore[assignment]
    try:
        config = lines_config(
            lines_root, tmp_path / "basis", preprocessing={"n_highly_variable": 6}
        )
        loaders = build_dataloaders(config, LINE_SPLIT)
    finally:
        loaders_module.select_genes = original  # type: ignore[assignment]

    assert seen == [2 * (N_CONTROL + 3 * N_PER_PERTURBATION)]
    assert loaders["train"].dataset.latent_dim == LATENT_DIM


# ------------------------------------------------- the axis is the run's, not the split's


def write_wide_context(path: Path, perturbations: list[str], genes: list[str], seed: int) -> Path:
    """One context measured over ``genes``, which may be wider than :data:`GENES`."""
    labels = [CONTROL] * N_CONTROL
    for gene in perturbations:
        labels += [gene] * N_PER_PERTURBATION
    counts = np.random.default_rng(seed).poisson(4.0, (len(labels), len(genes))).astype(np.float32)
    anndata.AnnData(
        X=sp.csr_matrix(counts),
        obs=pd.DataFrame(
            {"target_gene": pd.Categorical(labels)},
            index=[f"{path.stem}_cell{i:04d}" for i in range(len(labels))],
        ),
        var=pd.DataFrame(index=pd.Index(genes)),
    ).write_h5ad(path)
    return path


def _basis_genes(path: Path) -> list[str]:
    """The gene panel a cached PCA basis was fitted over, from its ``meta`` blob."""
    meta = json.loads(str(np.load(path, allow_pickle=False)["meta"]))
    return list(meta["gene_names"])


def _joint_config(lines_root: Path, atlas_root: Path, basis: Path) -> Config:
    """One config declaring both datasets, as the two-stage regime does."""
    cfg = _config({})
    return Config(
        {
            "datasets": {
                "pubs": lines_config(lines_root, basis)["data"],
                "atlas": atlas_config(atlas_root, basis)["data"],
            },
            "model": cfg["model"],
            "train": cfg["train"],
            "split": {"seed": 0},
        }
    )


def test_the_gene_axis_spans_the_whole_config_not_just_the_splits_datasets(
    lines_root: Path, tmp_path: Path
) -> None:
    """Both stages have to land on one axis, because they share one latent basis.

    The axis used to be built from the datasets a *split* reads, so stage one (the public lines)
    and stage two (the atlas) each got their own — and since the panel and the basis follow the
    axis, the fine-tune either trained in a rotated space or was refused outright. The atlas here
    measures five genes the public lines do not, so a per-split axis would be visibly wider.
    """
    atlas_root = tmp_path / "wide_atlas"
    atlas_root.mkdir()
    wide = GENES + [f"EXTRA{i}" for i in range(5)]
    write_wide_context(atlas_root / "atlas.h5ad", ["G1", "G2", "G3", "G4", "G5"], wide, seed=9)

    basis = tmp_path / "basis"
    cfg = _joint_config(lines_root, atlas_root, basis)

    build_dataloaders(cfg, LINE_SPLIT)
    stage_one = _basis_genes(basis / "X_pca.npz")
    assert sorted(stage_one) == sorted(GENES), "stage one should already be on the shared axis"

    loaders = build_dataloaders(cfg, PERTURBATION_SPLIT)
    stage_two = _basis_genes(basis / "X_pca.npz")
    assert stage_two == stage_one, "stage two moved the axis under the shared basis"
    assert all(not g.startswith("EXTRA") for g in stage_two)
    assert len(loaders["train"].dataset) > 0


def test_datasets_disagreeing_on_the_panel_size_are_refused(tmp_path: Path) -> None:
    """Two panels means two bases, which is the two-spaces bug one layer up."""
    from geneflow.data.loaders import _panel_settings

    basis = tmp_path / "basis"
    pubs = lines_config(tmp_path / "a", basis, preprocessing={"n_highly_variable": 8})["data"]
    atlas = atlas_config(tmp_path / "b", basis, preprocessing={"n_highly_variable": 6})["data"]
    cfg = Config({"datasets": {"pubs": pubs, "atlas": atlas}})
    with pytest.raises(ValueError, match="disagree on preprocessing.n_highly_variable"):
        _panel_settings(cfg)


def test_the_panel_size_is_read_from_a_datasets_config(tmp_path: Path) -> None:
    """It used to be read only from a top-level ``data`` block, which a joint config has not: the
    panel then quietly became the whole gene axis."""
    from geneflow.data.loaders import _panel_settings

    basis = tmp_path / "basis"
    block = lines_config(tmp_path / "a", basis, preprocessing={"n_highly_variable": 8})["data"]
    cfg = Config({"datasets": {"pubs": block}})
    assert _panel_settings(cfg)["n_highly_variable"] == 8


def test_a_pinned_panel_is_used_instead_of_selecting_one_per_split(
    lines_root: Path, tmp_path: Path
) -> None:
    """What makes the context-scaling curve a curve rather than three unrelated runs.

    The panel is normally chosen on the split's own training side. A sweep varies the training
    side deliberately, so each point would choose a different panel, and the shared latent basis —
    the thing that makes the points comparable at all — is then refused. Pinning is how every
    point lands in one space.
    """
    basis = tmp_path / "basis"
    wide = SplitSpec(train_lines=["A", "B"], val_lines=["C"], test_lines=["D"])
    narrow = SplitSpec(train_lines=["A"], val_lines=["C"], test_lines=["D"])
    cfg = lines_config(lines_root, basis, preprocessing={"n_highly_variable": 6})

    build_dataloaders(cfg, wide)
    pinned = _basis_genes(basis / "X_pca.npz")
    assert len(pinned) == 6

    # Without an explicit pin the cached basis now supplies the panel itself, rather than the
    # narrower training side choosing its own six genes and the basis then refusing them. That
    # refusal is what broke the KOLF2.1J fine-tune, and reselecting could never have been right:
    # either it agrees with the basis and the work was wasted, or it disagrees and nothing runs.
    build_dataloaders(cfg, narrow)
    assert _basis_genes(basis / "X_pca.npz") == pinned, "the basis was refitted or refused"

    loaders = build_dataloaders(cfg, narrow, panel=pinned)
    assert len(loaders["train"].dataset) > 0
    assert _basis_genes(basis / "X_pca.npz") == pinned, "the basis was refitted"


def test_a_pinned_panel_naming_genes_off_the_axis_is_refused(
    lines_root: Path, tmp_path: Path
) -> None:
    basis = tmp_path / "basis"
    cfg = lines_config(lines_root, basis)
    with pytest.raises(ValueError, match="does not carry"):
        build_dataloaders(cfg, LINE_SPLIT, panel=[*GENES[:4], "NOT_A_GENE"])
