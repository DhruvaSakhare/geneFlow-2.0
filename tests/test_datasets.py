"""The pairing dataset and the gene panel: the two things fitted or sampled per cell.

Nothing here reads a file. The populations are synthetic and tiny, and every cell carries its own
row index in its first latent dimension, so a test can say *which* cell a pair was drawn from
rather than only that the shapes were right.

The properties worth pinning:

* a pair is drawn from one experiment — a control cell of the same context and a perturbed cell
  of the same ``(context, target gene)``. Pairing across experiments would train the model to
  transport between contexts and call the result a perturbation effect;
* the collation produces exactly what ``Trainer.train_step`` unpacks;
* the same seed gives the same pairs, since the control partner is drawn at random and an
  unseeded draw makes two runs of one config incomparable;
* the gene panel is a fit, so it is fitted on the training side only.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from geneflow.data.datasets import (
    PerturbationBatch,
    PerturbSeqDataset,
    collate_perturbations,
)
from geneflow.data.preprocessing import select_genes
from geneflow.models.predictor import ExperimentKey, PopulationData

LATENT_DIM = 4
CONTROL = "non-targeting"


def build_dataset(
    plan: dict[str, dict[str, int]] | None = None,
    seed: int = 0,
) -> tuple[PerturbSeqDataset, dict[int, tuple[str, str]]]:
    """A dataset plus the truth of which cell each row is.

    Args:
        plan: ``{cell_line: {target_gene: n_cells}}``, controls included under ``CONTROL``.
        seed: Seed for the control draws.

    Returns:
        The dataset and ``{row: (cell_line, target_gene)}``.
    """
    plan = plan or {
        "A": {CONTROL: 20, "G1": 6, "G2": 4},
        "B": {CONTROL: 15, "G1": 5, "G3": 3},
    }
    rows: dict[int, tuple[str, str]] = {}
    lines: list[str] = []
    genes: list[str] = []
    for line, members in plan.items():
        for gene, n_cells in members.items():
            for _ in range(n_cells):
                rows[len(lines)] = (line, gene)
                lines.append(line)
                genes.append(gene)

    # First dimension is the row index, so a drawn pair can be traced back to its cell.
    latents = np.zeros((len(lines), LATENT_DIM), dtype=np.float32)
    latents[:, 0] = np.arange(len(lines))
    latents[:, 1:] = np.random.default_rng(1).normal(size=(len(lines), LATENT_DIM - 1))
    dataset = PerturbSeqDataset(
        latents=latents,
        cell_line=lines,
        target_gene=genes,
        control_label=CONTROL,
        rng=np.random.default_rng(seed),
    )
    return dataset, rows


# --------------------------------------------------------------------------- the index


def test_one_item_per_perturbed_cell() -> None:
    dataset, rows = build_dataset()
    perturbed = sum(1 for line_gene in rows.values() if line_gene[1] != CONTROL)
    assert len(dataset) == perturbed == 18


def test_experiments_exclude_the_controls() -> None:
    dataset, _ = build_dataset()
    assert dataset.experiments == [("A", "G1"), ("A", "G2"), ("B", "G1"), ("B", "G3")]
    assert dataset.cell_lines == ["A", "B"]
    assert dataset.experiment_keys[0] == ExperimentKey("A", "G1")
    assert dataset.n_control_cells("A") == 20
    assert dataset.n_perturbed_cells("B", "G3") == 3


def test_a_perturbation_without_its_own_controls_is_refused() -> None:
    """An effect measured against another context's controls is not an effect."""
    with pytest.raises(ValueError, match="no cells labelled"):
        PerturbSeqDataset(
            latents=np.zeros((2, LATENT_DIM), dtype=np.float32),
            cell_line=["A", "A"],
            target_gene=["G1", "G2"],
            control_label=CONTROL,
        )


def test_latents_and_labels_must_agree_in_length() -> None:
    with pytest.raises(ValueError, match="one of each is needed per cell"):
        PerturbSeqDataset(
            latents=np.zeros((3, LATENT_DIM), dtype=np.float32),
            cell_line=["A", "A"],
            target_gene=[CONTROL, "G1"],
        )


# --------------------------------------------------------------------------- the pairing


def test_every_pair_is_drawn_from_one_experiment() -> None:
    """The contract: same context for the control, same experiment for the perturbed cell."""
    dataset, rows = build_dataset()
    for index in range(len(dataset)):
        item = dataset[index]
        control_row = int(item["z_control"][0])
        perturbed_row = int(item["z_perturbed"][0])
        line, gene = rows[perturbed_row]
        assert item["cell_line"] == line
        assert item["target_gene"] == gene
        assert gene != CONTROL
        assert rows[control_row] == (line, CONTROL)


def test_every_perturbed_cell_appears_exactly_once_per_epoch() -> None:
    dataset, rows = build_dataset()
    drawn = sorted(int(dataset[i]["z_perturbed"][0]) for i in range(len(dataset)))
    assert drawn == sorted(row for row, (_, gene) in rows.items() if gene != CONTROL)


def test_the_control_partner_is_resampled_not_fixed() -> None:
    """The pairing is arbitrary by design, so it must not collapse onto one control cell."""
    dataset, _ = build_dataset()
    drawn = {int(dataset[0]["z_control"][0]) for _ in range(40)}
    assert len(drawn) > 1


def test_the_same_seed_draws_the_same_pairs() -> None:
    first, _ = build_dataset(seed=7)
    second, _ = build_dataset(seed=7)
    other, _ = build_dataset(seed=8)
    a, b, c = (
        [int(dataset[i]["z_control"][0]) for i in range(len(dataset))]
        for dataset in (first, second, other)
    )
    assert a == b
    assert a != c


def test_negative_and_out_of_range_indices() -> None:
    dataset, _ = build_dataset()
    assert dataset[-1]["target_gene"] == dataset[len(dataset) - 1]["target_gene"]
    with pytest.raises(IndexError):
        dataset[len(dataset)]


def test_torch_latents_are_accepted() -> None:
    dataset = PerturbSeqDataset(
        latents=torch.zeros(4, LATENT_DIM),
        cell_line=["A"] * 4,
        target_gene=[CONTROL, CONTROL, "G1", "G1"],
        control_label=CONTROL,
    )
    assert dataset.latents.dtype == np.float32
    assert dataset.latent_dim == LATENT_DIM
    assert len(dataset) == 2


# --------------------------------------------------------------------------- collation


def test_collate_produces_what_the_trainer_unpacks() -> None:
    dataset, _ = build_dataset()
    batch = collate_perturbations([dataset[i] for i in range(5)])

    assert isinstance(batch, PerturbationBatch)
    assert batch.z_control.shape == (5, LATENT_DIM)
    assert batch.z_perturbed.shape == (5, LATENT_DIM)
    assert batch.z_control.dtype is torch.float32
    assert batch.z_perturbed.dtype is torch.float32
    assert len(batch.cell_line) == len(batch.target_gene) == 5
    assert all(isinstance(name, str) for name in batch.cell_line)
    assert len(batch) == 5


def test_collate_ignores_the_dataset_tag_a_concat_adds() -> None:
    dataset, _ = build_dataset()
    item = dict(dataset[0]) | {"dataset": "perturb_seq"}
    assert collate_perturbations([item]).cell_line == [dataset[0]["cell_line"]]


def test_collate_refuses_an_empty_batch() -> None:
    with pytest.raises(ValueError, match="empty batch"):
        collate_perturbations([])


def test_batch_moves_to_a_device_without_touching_metadata() -> None:
    dataset, _ = build_dataset()
    batch = collate_perturbations([dataset[0]])
    moved = batch.to("cpu")
    assert moved.cell_line == batch.cell_line
    assert torch.equal(moved.z_control, batch.z_control)


# --------------------------------------------------------------------------- from_population


def _population() -> PopulationData:
    rng = np.random.default_rng(0)
    return PopulationData(
        control={"A": rng.normal(size=(12, LATENT_DIM)).astype(np.float32)},
        perturbed={
            ExperimentKey("A", "G1"): rng.normal(size=(5, LATENT_DIM)).astype(np.float32),
            ExperimentKey("A", "G2"): rng.normal(size=(3, LATENT_DIM)).astype(np.float32),
        },
        feature_names=[f"latent_{i}" for i in range(LATENT_DIM)],
    )


def test_from_population_keeps_every_cell() -> None:
    dataset = PerturbSeqDataset.from_population(_population(), control_label=CONTROL)
    assert len(dataset) == 8
    assert dataset.experiments == [("A", "G1"), ("A", "G2")]
    assert dataset.n_control_cells("A") == 12


def test_from_population_pairs_only_within_the_population() -> None:
    population = _population()
    dataset = PerturbSeqDataset.from_population(population, control_label=CONTROL)
    controls = {tuple(row) for row in population.control["A"]}
    for index in range(len(dataset)):
        assert tuple(dataset[index]["z_control"]) in controls


def test_from_anndata_reads_cached_latents() -> None:
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")

    obs = pd.DataFrame(
        {"cell_line": ["A"] * 6, "target_gene": [CONTROL, CONTROL, CONTROL, "G1", "G1", "G2"]},
        index=[f"cell{i}" for i in range(6)],
    )
    adata = anndata.AnnData(
        X=np.zeros((6, 3), dtype=np.float32),
        obs=obs,
        obsm={"X_pca": np.arange(6 * LATENT_DIM, dtype=np.float32).reshape(6, LATENT_DIM)},
    )
    dataset = PerturbSeqDataset.from_anndata(adata, latent_key="X_pca", control_label=CONTROL)
    assert len(dataset) == 3
    assert dataset.experiments == [("A", "G1"), ("A", "G2")]

    with pytest.raises(KeyError, match="obsm has no"):
        PerturbSeqDataset.from_anndata(adata, latent_key="X_uce")


# --------------------------------------------------------------------------- the gene panel


def _panel_matrix(n_cells: int = 60, n_genes: int = 10, seed: int = 0) -> np.ndarray:
    return np.abs(np.random.default_rng(seed).normal(1.0, 0.1, size=(n_cells, n_genes))).astype(
        np.float32
    )


def test_select_genes_returns_everything_when_the_panel_is_smaller_than_n_top() -> None:
    genes = [f"GENE{i}" for i in range(10)]
    assert select_genes(_panel_matrix(), n_top=50, gene_names=genes) == genes


def test_select_genes_rejects_an_unknown_flavor() -> None:
    with pytest.raises(ValueError, match="unknown HVG flavor"):
        select_genes(
            _panel_matrix(), n_top=3, flavor="loess", gene_names=[f"G{i}" for i in range(10)]
        )


def test_select_genes_needs_gene_names_for_a_plain_matrix() -> None:
    with pytest.raises(ValueError, match="gene_names is required"):
        select_genes(_panel_matrix(), n_top=3)


def test_select_genes_picks_the_variable_genes() -> None:
    genes = [f"GENE{i}" for i in range(10)]
    matrix = _panel_matrix()
    matrix[:, 3] *= np.random.default_rng(2).normal(1.0, 3.0, size=matrix.shape[0])
    matrix[:, 7] *= np.random.default_rng(3).normal(1.0, 3.0, size=matrix.shape[0])
    chosen = select_genes(matrix, n_top=3, gene_names=genes)
    assert len(chosen) == 3
    assert {"GENE3", "GENE7"} <= set(chosen)
    assert chosen == [gene for gene in genes if gene in set(chosen)]  # input order, deterministic


def test_select_genes_is_fitted_on_the_training_side_only() -> None:
    """A gene that only moves in the held-out line must not shape the training panel.

    Not a comment: the panel is chosen on the matrix it is handed, so a caller that hands it the
    whole dataset has chosen the decoder's output space by what the model is about to be scored
    on. This asserts the two answers really do differ, which is what makes passing the training
    side a decision rather than a formality.
    """
    genes = [f"GENE{i}" for i in range(10)]
    train = _panel_matrix(seed=0)
    held_out = _panel_matrix(seed=1)
    # GENE5 is flat everywhere the model trains and wild in the held-out line alone.
    held_out[:, 5] *= np.random.default_rng(4).normal(1.0, 5.0, size=held_out.shape[0])

    on_train = select_genes(train, n_top=3, gene_names=genes)
    on_everything = select_genes(np.vstack([train, held_out]), n_top=3, gene_names=genes)
    assert "GENE5" not in on_train
    assert "GENE5" in on_everything


def test_select_genes_delegates_the_scanpy_flavors() -> None:
    """A run that wants exactly ``scanpy.pp.highly_variable_genes`` gets it.

    Only the count is left loose: scanpy's binning marks whole bins, so it can return a few more
    than ``n_top``, and pinning that number would be pinning scanpy's version rather than ours.
    """
    pytest.importorskip("scanpy")
    genes = [f"GENE{i}" for i in range(30)]
    matrix = np.log1p(
        np.random.default_rng(0).poisson(4.0, (80, 30)).astype(np.float32)
    )
    chosen = select_genes(matrix, n_top=5, flavor="cell_ranger", gene_names=genes)
    assert 5 <= len(chosen) < len(genes)
    assert chosen == [gene for gene in genes if gene in set(chosen)]


def test_select_genes_pools_across_batches_by_median_rank() -> None:
    """A gene variable in one line of three should lose to one variable in all three."""
    genes = [f"GENE{i}" for i in range(8)]
    blocks, labels = [], []
    for i, line in enumerate(["A", "B", "C"]):
        block = _panel_matrix(n_cells=40, n_genes=8, seed=10 + i)
        block[:, 1] *= np.random.default_rng(20 + i).normal(1.0, 4.0, size=block.shape[0])
        if line == "A":
            block[:, 2] *= np.random.default_rng(30).normal(1.0, 12.0, size=block.shape[0])
        blocks.append(block)
        labels += [line] * block.shape[0]
    chosen = select_genes(np.vstack(blocks), n_top=1, gene_names=genes, batches=labels)
    assert chosen == ["GENE1"]


def test_pairs_a_perturbed_cell_with_a_control_from_its_own_batch() -> None:
    """The point of the batch column: the control must come from the same batch, every time.

    Built so that pooling is detectable rather than merely possible. Batch "b0" and batch "b1"
    have disjoint control rows, so a single mismatched draw is visible, and 200 draws make a
    pooled sampler essentially certain to be caught.
    """
    n = 40
    latents = np.zeros((n, 3), dtype=np.float32)
    cell_line = ["LINE"] * n
    # rows 0-9 controls in b0, 10-19 controls in b1, 20-29 perturbed in b0, 30-39 perturbed in b1
    target_gene = ["non-targeting"] * 20 + ["GENE"] * 20
    batch = ["b0"] * 10 + ["b1"] * 10 + ["b0"] * 10 + ["b1"] * 10
    data = PerturbSeqDataset(
        latents,
        cell_line,
        target_gene,
        batch=batch,
        rng=np.random.default_rng(0),
    )
    # Mark each control row with its batch so the drawn cell can be identified.
    for row in range(10):
        data.latents[row] = 0.0
    for row in range(10, 20):
        data.latents[row] = 1.0

    for _ in range(200):
        index = int(np.random.default_rng().integers(len(data)))
        item = data[index]
        perturbed_row = int(data._rows[index])
        expected = 0.0 if batch[perturbed_row] == "b0" else 1.0
        assert float(np.asarray(item["z_control"])[0]) == expected, (
            "a control was drawn from the other batch, so the pool is not being matched"
        )
    assert data.unmatched == 0


def test_counts_the_fallback_when_a_batch_has_no_controls() -> None:
    """A batch with no controls must still serve, and must say that it did.

    Silently pooling would leave those cells batch-confounded with nothing in the output to show
    it, which is the failure mode this whole change exists to remove.
    """
    n = 30
    latents = np.zeros((n, 3), dtype=np.float32)
    target_gene = ["non-targeting"] * 10 + ["GENE"] * 20
    # Controls only in b0; the perturbed cells in rows 20-29 sit in b1 with no controls at all.
    batch = ["b0"] * 10 + ["b0"] * 10 + ["b1"] * 10
    data = PerturbSeqDataset(
        latents,
        ["LINE"] * n,
        target_gene,
        batch=batch,
        rng=np.random.default_rng(1),
    )
    for index in range(len(data)):
        data[index]
    assert data.unmatched > 0, "the fallback fired but was not counted"


def test_refuses_a_batch_column_that_does_not_cover_every_cell() -> None:
    """Half a batch column is worse than none: some cells matched, the rest quietly pooled."""
    with pytest.raises(ValueError, match="batch labels"):
        PerturbSeqDataset(
            np.zeros((10, 3), dtype=np.float32),
            ["LINE"] * 10,
            ["non-targeting"] * 5 + ["GENE"] * 5,
            batch=["b0"] * 4,
        )
