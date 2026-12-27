"""The conditioning assembler, on the first configuration: cell-line context plus frozen STRING.

The properties tested here are the ones an ablation result rests on. A layer must keep its width
and its token whether or not it has anything to say for a given key, ``fit`` must learn from the
training lines only, and the same inputs must give the same tokens — otherwise "the model does
worse without STRING" is a statement about plumbing rather than about STRING.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from geneflow.conditioning.assembler import ConditioningAssembler
from geneflow.conditioning.cell_context import CellEmbeddingContext
from geneflow.conditioning.gene_knowledge import SPACEEmbedding
from geneflow.models.cross_attention import LayerTokenizer

LATENT = 8
SPACE_DIM = 6
TRAIN_LINES = ["K562", "HepG2"]
HELD_OUT = "KOLF2.1J"
GENES = ["SMARCA5", "TADA1", "NOTAGENE"]


def write_space_npz(path: Path, genes: list[str], dim: int = SPACE_DIM) -> Path:
    """A small synthetic stand-in for the released SPACE vectors.

    The real asset is on the cluster and is not reachable from here, so the loader is exercised
    against a file of the same shape: gene symbols keyed to fixed-width float vectors.
    """
    rng = np.random.default_rng(0)
    np.savez(
        path,
        genes=np.array(genes),
        embeddings=rng.normal(size=(len(genes), dim)).astype(np.float32),
    )
    return path


def control_latents(lines: list[str], seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        line: rng.normal(loc=i, size=(16, LATENT)).astype(np.float32)
        for i, line in enumerate(lines)
    }


@pytest.fixture
def space_path(tmp_path: Path) -> Path:
    # NOTAGENE is deliberately absent: STRING's coverage of a perturbation panel is partial.
    return write_space_npz(tmp_path / "space.npz", ["SMARCA5", "TADA1"])


@pytest.fixture
def assembler(space_path: Path) -> ConditioningAssembler:
    return ConditioningAssembler(
        [
            CellEmbeddingContext(include_dispersion=True),
            SPACEEmbedding(embeddings=space_path, dim=SPACE_DIM),
        ],
        append_coverage=True,
        standardise=True,
    ).fit(
        TRAIN_LINES,
        GENES[:2],
        control_latents=control_latents(TRAIN_LINES),
    )


# ------------------------------------------------------------------ SPACE loading


def test_space_loads_synthetic_asset(space_path: Path) -> None:
    source = SPACEEmbedding(embeddings=space_path, dim=SPACE_DIM).load()
    assert source.is_loaded
    assert source.covers(["SMARCA5", "NOTAGENE"]).tolist() == [True, False]
    assert source.embed(["SMARCA5"]).shape == (1, SPACE_DIM)
    assert np.allclose(source.embed(["NOTAGENE"]), 0.0)


def test_space_reads_a_text_table(tmp_path: Path) -> None:
    path = tmp_path / "space.tsv"
    path.write_text("SMARCA5\t" + "\t".join(["0.5"] * SPACE_DIM) + "\n", encoding="utf-8")
    source = SPACEEmbedding(embeddings=path, dim=SPACE_DIM).load()
    assert np.allclose(source.embed(["SMARCA5"]), 0.5)


def test_space_rejects_a_width_that_disagrees_with_the_config(space_path: Path) -> None:
    with pytest.raises(ValueError, match="wide"):
        SPACEEmbedding(embeddings=space_path, dim=SPACE_DIM + 1).load()


def test_space_names_a_missing_file_rather_than_returning_zeros(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="cluster"):
        SPACEEmbedding(embeddings=tmp_path / "absent.npz", dim=SPACE_DIM).load()


def test_space_maps_string_protein_ids_through_an_alias_table(tmp_path: Path) -> None:
    path = write_space_npz(tmp_path / "space.npz", ["9606.ENSP00000269305"])
    aliases = tmp_path / "aliases.tsv"
    aliases.write_text("9606.ENSP00000269305\tSMARCA5\tEnsembl\n", encoding="utf-8")

    with pytest.raises(ValueError, match="protein.aliases"):
        SPACEEmbedding(embeddings=path, dim=SPACE_DIM).load()

    source = SPACEEmbedding(embeddings=path, dim=SPACE_DIM, aliases=aliases).load()
    assert source.covers(["SMARCA5"]).tolist() == [True]


def test_space_restricts_to_the_project_gene_space(tmp_path: Path) -> None:
    path = write_space_npz(tmp_path / "space.npz", ["SMARCA5", "TADA1"])
    source = SPACEEmbedding(embeddings=path, dim=SPACE_DIM, gene_names=["SMARCA5"]).load()
    assert source.covers(["SMARCA5", "TADA1"]).tolist() == [True, False]


# ------------------------------------------------------------------ fit


def test_unfitted_assembler_raises_rather_than_assembling_a_zero_width_block(
    space_path: Path,
) -> None:
    source = CellEmbeddingContext(include_dispersion=True)
    assert source.dim == 0  # the width comes from the control latents
    assembler = ConditioningAssembler(
        [source, SPACEEmbedding(embeddings=space_path, dim=SPACE_DIM)]
    )
    with pytest.raises(RuntimeError, match="fit has not been called"):
        assembler.assemble_blocks(["K562"], ["SMARCA5"])
    with pytest.raises(RuntimeError, match="fit has not been called"):
        assembler.assemble(["K562"], ["SMARCA5"])


def test_fit_learns_the_cell_context_width_from_control_latents(assembler) -> None:
    assert assembler.fitted
    assert assembler.layer_dims() == {
        "cell_embedding": 2 * LATENT,  # mean and dispersion
        "space": SPACE_DIM,
    }


def test_fit_without_control_latents_says_which_layer_needs_them(space_path: Path) -> None:
    assembler = ConditioningAssembler(
        [
            CellEmbeddingContext(include_dispersion=True),
            SPACEEmbedding(embeddings=space_path, dim=SPACE_DIM),
        ]
    )
    with pytest.raises(ValueError, match="cell_embedding"):
        assembler.fit(TRAIN_LINES, GENES[:2])


def test_fit_does_not_peek_at_a_held_out_line(space_path: Path) -> None:
    """The held-out context must stay held out: it is the thing being generalised to."""
    latents = control_latents(TRAIN_LINES + [HELD_OUT])
    assembler = ConditioningAssembler(
        [
            CellEmbeddingContext(include_dispersion=True),
            SPACEEmbedding(embeddings=space_path, dim=SPACE_DIM),
        ]
    ).fit(TRAIN_LINES, GENES[:2], control_latents=latents)

    context = assembler.sources[0]
    assert context.covers(TRAIN_LINES).all()
    assert not context.covers([HELD_OUT]).any()

    # At evaluation time the held-out line arrives as a masked token of the right width, not as
    # a line the model has already seen a summary of.
    blocks, coverage = assembler.assemble_blocks([HELD_OUT], ["SMARCA5"])
    assert blocks["cell_embedding"].shape == (1, 2 * LATENT)
    assert not coverage["cell_embedding"].any()
    assert torch.allclose(blocks["cell_embedding"], torch.zeros(1, 2 * LATENT))


def test_fit_statistics_standardise_each_block(space_path: Path) -> None:
    assembler = ConditioningAssembler(
        [
            CellEmbeddingContext(include_dispersion=True),
            SPACEEmbedding(embeddings=space_path, dim=SPACE_DIM),
        ],
        standardise=True,
    ).fit(TRAIN_LINES, ["SMARCA5", "TADA1"], control_latents=control_latents(TRAIN_LINES))

    blocks, _ = assembler.assemble_blocks(TRAIN_LINES, ["SMARCA5", "TADA1"])
    for name, block in blocks.items():
        assert abs(float(block.mean())) < 1e-4, name
        assert abs(float(block.std(unbiased=False)) - 1.0) < 1e-3, name


# ------------------------------------------------------------------ assembling


def test_blocks_and_coverage_match_the_configured_layers(assembler) -> None:
    lines = ["K562", "HepG2", HELD_OUT]
    genes = ["SMARCA5", "NOTAGENE", "TADA1"]
    blocks, coverage = assembler.assemble_blocks(lines, genes)

    assert set(blocks) == {"cell_embedding", "space"}
    assert blocks["cell_embedding"].shape == (3, 2 * LATENT)
    assert blocks["space"].shape == (3, SPACE_DIM)
    assert coverage["cell_embedding"].tolist() == [True, True, False]
    assert coverage["space"].tolist() == [True, False, True]


def test_a_gene_the_asset_misses_is_a_zero_row_not_a_narrow_one(assembler) -> None:
    blocks, coverage = assembler.assemble_blocks(["K562"], ["NOTAGENE"])
    assert blocks["space"].shape == (1, SPACE_DIM)
    assert torch.allclose(blocks["space"], torch.zeros(1, SPACE_DIM))
    assert not coverage["space"].any()


def test_tokens_have_one_token_per_layer_at_the_configured_width(assembler) -> None:
    blocks, coverage = assembler.assemble_blocks(["K562", "HepG2"], ["SMARCA5", "NOTAGENE"])
    tokenizer = LayerTokenizer(assembler.layer_dims(), token_dim=12)
    tokens = tokenizer(blocks, coverage)

    assert tokens.names == ["cell_embedding", "space"]
    assert tokens.values.shape == (2, 2, 12)
    assert tokens.mask.shape == (2, 2)
    assert tokens.mask[:, tokens.index("space")].tolist() == [True, False]


def test_masking_a_layer_leaves_the_shape_unchanged(assembler) -> None:
    blocks, coverage = assembler.assemble_blocks(["K562", "HepG2"], ["SMARCA5", "TADA1"])
    tokenizer = LayerTokenizer(assembler.layer_dims(), token_dim=12)
    tokens = tokenizer(blocks, coverage)
    ablated = tokens.drop("space")

    assert ablated.values.shape == tokens.values.shape
    assert ablated.names == tokens.names
    assert not ablated.mask[:, ablated.index("space")].any()
    assert ablated.mask[:, ablated.index("cell_embedding")].all()


def test_an_absent_asset_gives_a_masked_token_not_a_dropped_layer() -> None:
    """With no SPACE file at all the layer is still there, at full width, masked everywhere."""
    assembler = ConditioningAssembler(
        [
            CellEmbeddingContext(include_dispersion=True),
            SPACEEmbedding(embeddings=None, dim=SPACE_DIM),
        ]
    ).fit(
        TRAIN_LINES,
        GENES[:2],
        control_latents=control_latents(TRAIN_LINES),
        require_assets=False,
    )

    assert assembler.layer_dims()["space"] == SPACE_DIM
    assert "space" in assembler.unavailable

    blocks, coverage = assembler.assemble_blocks(["K562"], ["SMARCA5"])
    assert blocks["space"].shape == (1, SPACE_DIM)
    assert not coverage["space"].any()

    tokens = LayerTokenizer(assembler.layer_dims(), token_dim=12)(blocks, coverage)
    assert tokens.n_layers == 2
    assert tokens.names == ["cell_embedding", "space"]


def test_an_absent_asset_raises_by_default() -> None:
    """The default refuses: an arm named "with STRING" must not quietly run on zeros."""
    assembler = ConditioningAssembler(
        [
            CellEmbeddingContext(include_dispersion=True),
            SPACEEmbedding(embeddings=None, dim=SPACE_DIM),
        ]
    )
    with pytest.raises(ValueError, match="embeddings"):
        assembler.fit(TRAIN_LINES, GENES[:2], control_latents=control_latents(TRAIN_LINES))


def test_the_same_inputs_give_the_same_tokens(assembler) -> None:
    args = (["K562", "HepG2", HELD_OUT], ["SMARCA5", "NOTAGENE", "TADA1"])
    first_blocks, first_coverage = assembler.assemble_blocks(*args)
    second_blocks, second_coverage = assembler.assemble_blocks(*args)

    for name in first_blocks:
        assert torch.equal(first_blocks[name], second_blocks[name])
        assert torch.equal(first_coverage[name], second_coverage[name])


def test_a_row_does_not_depend_on_the_rest_of_the_batch(assembler) -> None:
    """Per-row conditioning: batching must not mix keys."""
    whole, _ = assembler.assemble_blocks(["K562", "HepG2"], ["SMARCA5", "TADA1"])
    alone, _ = assembler.assemble_blocks(["HepG2"], ["TADA1"])
    for name in whole:
        assert torch.equal(whole[name][1:], alone[name])


def test_embeddings_are_cached_per_key(assembler) -> None:
    """Once per run, not once per batch: the sources behind the keys read files."""
    space = assembler.sources[1]
    calls: list[list[str]] = []
    inner = space.embed

    def counting(keys: list[str]) -> np.ndarray:
        calls.append(list(keys))
        return inner(keys)

    space.embed = counting  # type: ignore[method-assign]
    assembler.assemble_blocks(["K562"], ["TADA1"])
    assembler.assemble_blocks(["HepG2", "K562"], ["TADA1", "TADA1"])
    assert calls == []  # TADA1 was already embedded while fitting

    assembler.assemble_blocks(["K562"], ["NOTAGENE"])
    assembler.assemble_blocks(["K562"], ["NOTAGENE"])
    assert calls == [["NOTAGENE"]]


# ------------------------------------------------------------------ the flat path


def test_flat_vector_carries_every_block_and_a_coverage_flag(assembler) -> None:
    vector = assembler.assemble(["K562", "HepG2"], ["SMARCA5", "NOTAGENE"])
    assert vector.dim == 2 * LATENT + SPACE_DIM + 2
    assert vector.layout["cell_embedding"] == (0, 2 * LATENT)
    assert vector.layout["space"] == (2 * LATENT, 2 * LATENT + SPACE_DIM)
    assert vector.block("_coverage").tolist() == [[1.0, 1.0], [1.0, 0.0]]
    assert torch.allclose(vector.block("space")[1], torch.zeros(SPACE_DIM))


def test_flat_vector_matches_the_blocks_it_came_from(assembler) -> None:
    lines, genes = ["K562", "HepG2"], ["SMARCA5", "TADA1"]
    blocks, _ = assembler.assemble_blocks(lines, genes)
    vector = assembler.assemble(lines, genes)
    for name, block in blocks.items():
        assert torch.allclose(vector.block(name), block)


# ------------------------------------------- persisting what fit decided


def test_the_fitted_state_round_trips_through_state_dict(
    assembler: ConditioningAssembler, space_path: Path
) -> None:
    """A checkpoint is not self-contained without this.

    The field's weights were trained against one token layout and one standardisation, and both
    are decided by ``fit`` rather than by the model. A fresh assembler standardises differently,
    which changes every prediction and raises nothing — so the state has to travel with the
    weights.
    """
    before = assembler.assemble(TRAIN_LINES[:1], GENES[:1])

    restored = ConditioningAssembler(
        [
            CellEmbeddingContext(include_dispersion=True),
            SPACEEmbedding(embeddings=space_path, dim=SPACE_DIM),
        ],
        append_coverage=True,
        standardise=True,
    )
    assert not restored.fitted
    restored.load_state_dict(assembler.state_dict())
    assert restored.fitted

    after = restored.assemble(TRAIN_LINES[:1], GENES[:1])
    assert torch.allclose(before.values, after.values, atol=1e-6)
    assert before.layout == after.layout


def test_restoring_state_needs_no_control_latents(
    assembler: ConditioningAssembler, space_path: Path
) -> None:
    """The point of persisting it: evaluating a checkpoint must not reread the training data.

    ``CellEmbeddingContext`` has width 0 until it has summarised control cells, and the velocity
    field is sized from those widths. If that could only come from a refit, scoring a saved model
    would mean reloading the contexts it was trained on, and quietly producing different
    conditioning whenever that data moved.
    """
    restored = ConditioningAssembler(
        [
            CellEmbeddingContext(include_dispersion=True),
            SPACEEmbedding(embeddings=space_path, dim=SPACE_DIM),
        ],
        append_coverage=True,
        standardise=True,
    ).load_state_dict(assembler.state_dict())
    cell_embedding = restored.sources[0]
    assert cell_embedding.dim > 0
    assert cell_embedding.covers(TRAIN_LINES).all()


def test_state_from_a_different_configuration_is_refused(
    assembler: ConditioningAssembler
) -> None:
    """A quiet layout mismatch is worse than a stop: the weights would read the wrong columns."""
    narrower = ConditioningAssembler(
        [CellEmbeddingContext(include_dispersion=True)],
        append_coverage=True,
        standardise=True,
    )
    with pytest.raises(KeyError, match="does not build"):
        narrower.load_state_dict(assembler.state_dict())


def test_a_checkpoint_without_conditioning_state_is_named_as_such(
    assembler: ConditioningAssembler, space_path: Path
) -> None:
    """Checkpoints written before this existed cannot be scored, and should say so."""
    fresh = ConditioningAssembler(
        [
            CellEmbeddingContext(include_dispersion=True),
            SPACEEmbedding(embeddings=space_path, dim=SPACE_DIM),
        ],
        append_coverage=True,
        standardise=True,
    )
    with pytest.raises(KeyError, match="learn from data"):
        fresh.load_state_dict({"fitted": True, "stats": {}, "sources": {}})
