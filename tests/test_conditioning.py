import numpy as np
import pytest
import torch

from geneflow.conditioning.assembler import ConditioningAssembler, ConditioningVector
from geneflow.conditioning.cell_context import CellEmbeddingContext


def test_cell_embedding_context_summarises_mean_and_dispersion():
    latents = {"K562": np.random.randn(50, 8), "HepG2": np.random.randn(30, 8)}
    ctx = CellEmbeddingContext(latents, include_dispersion=True)
    assert ctx.dim == 16
    emb = ctx.embed(["K562", "HepG2"])
    assert emb.shape == (2, 16)
    assert np.allclose(emb[0, :8], latents["K562"].mean(axis=0), atol=1e-5)


def test_cell_embedding_context_reports_missing_lines():
    ctx = CellEmbeddingContext({"K562": np.random.randn(10, 4)})
    assert ctx.covers(["K562", "Jurkat"]).tolist() == [True, False]
    assert np.allclose(ctx.embed(["Jurkat"]), 0.0)


def test_assembler_layout_and_width():
    ctx = CellEmbeddingContext({"K562": np.random.randn(10, 4)}, include_dispersion=False)
    assembler = ConditioningAssembler([ctx], append_coverage=True)
    assert assembler.dim == 5  # 4 embedding columns + 1 coverage flag
    assert assembler.layout["cell_embedding"] == (0, 4)
    assert assembler.layout["_coverage"] == (4, 5)


def test_assembler_rejects_mismatched_key_lengths():
    assembler = ConditioningAssembler([CellEmbeddingContext({"K562": np.random.randn(5, 2)})])
    with pytest.raises(ValueError):
        assembler.assemble(["K562", "HepG2"], ["SMARCA5"])


def test_conditioning_vector_blocks_and_ablation():
    values = torch.arange(12, dtype=torch.float32).reshape(2, 6)
    cv = ConditioningVector(values=values, layout={"a": (0, 3), "b": (3, 6)})
    assert cv.dim == 6
    assert torch.allclose(cv.block("b"), values[:, 3:])

    ablated = cv.zero_block("a")
    assert torch.allclose(ablated.block("a"), torch.zeros(2, 3))
    assert torch.allclose(ablated.block("b"), values[:, 3:])
    assert torch.allclose(cv.block("a"), values[:, :3])  # original untouched
