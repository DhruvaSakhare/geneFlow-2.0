"""The paper conditioning layer: corpus loading, embedding, caching and masking."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import yaml

from geneflow.conditioning.literature import PaperContext, PaperCorpus, PaperRecord
from geneflow.conditioning.text_embedding import (
    EmbeddingCache,
    HashingEmbedder,
    chunk_text,
    embed_document,
    get_embedder,
)
from geneflow.models.cross_attention import LayerTokenizer


def _manifest(tmp_path, with_text: bool = True):
    (tmp_path / "text").mkdir(exist_ok=True)
    if with_text:
        (tmp_path / "text" / "kolf.design.txt").write_text(
            "CRISPRi in KOLF2.1J iPSCs, dCas9-KRAB, harvested on day six across three batches.",
            encoding="utf-8",
        )
    papers = {
        "papers": [
            {
                "id": "kolf21j_atlas",
                "title": "Perturbation cell atlas of human iPSCs",
                "dataset": "kolf21j",
                "cell_lines": ["KOLF2.1J"],
                "sections": {
                    "design": {"file": "text/kolf.design.txt"},
                    "context": "Human induced pluripotent stem cells, feeder-free.",
                },
            },
            {
                "id": "replogle_2022",
                "title": "Genome-scale Perturb-seq",
                "cell_lines": ["K562", "RPE1"],
                "sections": {"design": "Genome-scale CRISPRi, day eight harvest."},
            },
        ]
    }
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(papers), encoding="utf-8")
    return path


def test_chunk_text_covers_the_whole_document():
    text = "\n\n".join(f"paragraph {i} " + "word " * 40 for i in range(20))
    chunks = chunk_text(text, max_chars=500, overlap=50)
    assert len(chunks) > 1
    assert all(len(chunk) <= 500 for chunk in chunks)
    assert "paragraph 0" in chunks[0] and "paragraph 19" in chunks[-1]


def test_chunk_text_splits_a_paragraph_with_no_breaks():
    chunks = chunk_text("x" * 2500, max_chars=1000, overlap=100)
    assert len(chunks) >= 3
    assert all(len(chunk) <= 1000 for chunk in chunks)


def test_chunk_text_on_short_and_empty_input():
    assert chunk_text("short") == ["short"]
    assert chunk_text("   ") == []


def test_hashing_embedder_is_deterministic_and_text_dependent():
    embedder = HashingEmbedder(dim=64)
    a, b = embedder.embed_texts(["CRISPRi day six"]), embedder.embed_texts(["CRISPRi day six"])
    assert np.array_equal(a, b)
    other = embedder.embed_texts(["something else entirely"])
    assert not np.allclose(a, other)


def test_embed_document_pools_to_unit_norm():
    vector = embed_document("word " * 5000, HashingEmbedder(dim=32), max_chars=200, overlap=20)
    assert vector.shape == (32,)
    assert vector.dtype == np.float32
    assert pytest.approx(float(np.linalg.norm(vector)), abs=1e-5) == 1.0


def test_embed_document_rejects_empty_text():
    with pytest.raises(ValueError):
        embed_document("  ", HashingEmbedder(dim=8))


def test_cache_round_trip_and_signature_isolation(tmp_path):
    cache = EmbeddingCache(tmp_path / "cache")
    first = embed_document("some paper text", HashingEmbedder(dim=16), cache=cache)
    assert (tmp_path / "cache").exists()
    # A second call must come back from disk, not from the encoder.
    assert np.array_equal(cache.get(HashingEmbedder(dim=16).signature, "some paper text"), first)
    # A different backend signature must not read it.
    assert cache.get(HashingEmbedder(dim=32).signature, "some paper text") is None


def test_disabled_cache_writes_nothing(tmp_path):
    cache = EmbeddingCache(None)
    assert not cache.enabled
    cache.put("sig", "text", np.zeros(4, dtype=np.float32))
    assert list(tmp_path.iterdir()) == []


def test_get_embedder_rejects_unknown_backend_and_stray_kwargs():
    assert isinstance(get_embedder("hashing", dim=8), HashingEmbedder)
    with pytest.raises(KeyError):
        get_embedder("gpt")
    with pytest.raises(TypeError):
        get_embedder("hashing", model="all-mpnet-base-v2")


def test_record_text_orders_sections_and_skips_empty_ones():
    record = PaperRecord(
        id="p", title="T", sections={"readout": "ten-x", "design": "crispri", "empty": "  "}
    )
    text = record.text()
    assert text.index("design") < text.index("readout")
    assert "empty" not in text
    assert PaperRecord(id="p").text() == ""


def test_corpus_loads_inline_and_file_sections(tmp_path):
    corpus = PaperCorpus.from_manifest(_manifest(tmp_path))
    assert len(corpus) == 2
    atlas = next(r for r in corpus if r.id == "kolf21j_atlas")
    assert "day six" in atlas.sections["design"]
    assert "feeder-free" in atlas.sections["context"]
    assert corpus.by_cell_line()["RPE1"].id == "replogle_2022"
    assert corpus.without_text() == []


def test_corpus_tolerates_a_declared_paper_with_no_text_yet(tmp_path):
    corpus = PaperCorpus.from_manifest(_manifest(tmp_path, with_text=False))
    atlas = next(r for r in corpus if r.id == "kolf21j_atlas")
    assert atlas.sections["design"] == ""
    assert atlas.has_text  # the inline context section is still there


def test_corpus_rejects_a_line_claimed_by_two_papers():
    corpus = PaperCorpus(
        [
            PaperRecord(id="a", cell_lines=["K562"], sections={"design": "x"}),
            PaperRecord(id="b", cell_lines=["K562"], sections={"design": "y"}),
        ]
    )
    with pytest.raises(ValueError, match="two source papers"):
        corpus.by_cell_line()


def test_corpus_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump({"papers": [{"id": "a"}, {"id": "a"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        PaperCorpus.from_manifest(path)


def test_paper_context_embeds_once_per_paper_and_shares_it_across_lines(tmp_path):
    context = PaperContext(
        corpus=PaperCorpus.from_manifest(_manifest(tmp_path)),
        backend="hashing",
        dim=64,
        cache_dir=tmp_path / "cache",
    ).build()

    assert context.dim == 64
    assert context.n_embedded == 2
    embedded = context.embed(["K562", "RPE1", "KOLF2.1J"])
    assert embedded.shape == (3, 64)
    # Two lines from the same paper get the same token; a different paper differs.
    assert np.array_equal(embedded[0], embedded[1])
    assert not np.allclose(embedded[0], embedded[2])
    assert context.paper_for("K562").id == "replogle_2022"


def test_paper_context_masks_an_unknown_cell_line(tmp_path):
    context = PaperContext(
        corpus=PaperCorpus.from_manifest(_manifest(tmp_path)), dim=32, cache_dir=None
    ).build()
    assert context.covers(["K562", "Jurkat"]).tolist() == [True, False]
    assert np.allclose(context.embed(["Jurkat"]), 0.0)


def test_paper_context_without_any_text_degrades_rather_than_failing():
    corpus = PaperCorpus([PaperRecord(id="pending", cell_lines=["K562"])])
    context = PaperContext(corpus=corpus, dim=16).build()
    assert context.n_embedded == 0
    assert context.covers(["K562"]).tolist() == [False]
    assert context.embed(["K562"]).shape == (1, 16)


def test_paper_context_needs_a_width_when_it_has_nothing_to_embed():
    with pytest.raises(ValueError, match="no embeddings and no configured dim"):
        PaperContext(corpus=PaperCorpus([PaperRecord(id="pending")])).build()


def test_corpus_mean_fallback_covers_everything(tmp_path):
    context = PaperContext(
        corpus=PaperCorpus.from_manifest(_manifest(tmp_path)),
        dim=32,
        fallback="corpus_mean",
    ).build()
    assert context.covers(["Jurkat"]).tolist() == [True]
    assert not np.allclose(context.embed(["Jurkat"]), 0.0)


def test_paper_context_rejects_an_unknown_fallback():
    with pytest.raises(ValueError, match="fallback"):
        PaperContext(fallback="guess")


def test_paper_context_checks_the_configured_width(tmp_path):
    with pytest.raises(ValueError, match="config says"):
        PaperContext(
            corpus=PaperCorpus.from_manifest(_manifest(tmp_path)),
            embedder=HashingEmbedder(dim=64),
            dim=128,
        ).build()


def test_from_config_round_trip(tmp_path):
    manifest = _manifest(tmp_path)
    context = PaperContext.from_config(
        {
            "manifest": manifest.name,
            "embedder": "hashing",
            "dim": 48,
            "cache_dir": "cache",
            "sections": ["design"],
            "fallback": "mask",
        },
        root=tmp_path,
    ).build()
    assert context.dim == 48
    assert context.n_embedded == 2
    assert (tmp_path / "cache").exists()


def test_paper_token_is_one_more_ablatable_token(tmp_path):
    """The layer must slot into the existing cross-attention without reshaping anything."""
    context = PaperContext(
        corpus=PaperCorpus.from_manifest(_manifest(tmp_path)), dim=32
    ).build()
    lines = ["K562", "Jurkat"]
    blocks = {
        "cell_embedding": torch.randn(2, 8),
        "paper": torch.from_numpy(context.embed(lines)),
    }
    coverage = {
        "cell_embedding": torch.ones(2, dtype=torch.bool),
        "paper": torch.from_numpy(context.covers(lines)),
    }
    tokenizer = LayerTokenizer({"cell_embedding": 8, "paper": context.dim}, token_dim=16)
    tokens = tokenizer(blocks, coverage)

    assert tokens.names == ["cell_embedding", "paper"]
    assert tokens.values.shape == (2, 2, 16)
    # Jurkat has no paper, so its paper token is masked; K562's is not.
    assert tokens.mask[:, tokens.index("paper")].tolist() == [True, False]
    # And the layer drops out by masking, weights untouched.
    assert tokens.drop("paper").mask[:, tokens.index("paper")].tolist() == [False, False]
