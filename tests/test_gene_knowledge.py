"""Tests for the gene-knowledge conditioning layers.

Each layer is tested for the property it exists to provide, not merely for running: a
co-dependency embedding that does not put co-dependent genes together is useless however clean its
shapes are. The ablation these layers feed can only say "this layer carries no signal" if the
layer is known to encode its signal in the first place.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from geneflow.conditioning.gene_knowledge import DepMapCoDependency

# --------------------------------------------------------------------------- depmap


def _pie_source(tmp_path, genes, profiles, index="pert"):
    """Write a DepMap source in the Arc `pie` layout the cluster actually has."""
    directory = tmp_path / "depmap_gene_effect"
    directory.mkdir(exist_ok=True)
    np.save(directory / "embeddings.npy", np.asarray(profiles, dtype=np.float32))
    (directory / "meta.json").write_text(
        json.dumps({"keys": list(genes), "index": index, "dim": len(profiles[0])})
    )
    return directory


def test_depmap_embedding_puts_co_dependent_genes_together(tmp_path) -> None:
    """The property the layer exists for, not merely that it runs.

    Genes acting in one process have correlated viability profiles across lines. Here AAA and BBB
    share a profile, CCC is its negation and DDD is unrelated, so a correct embedding must place
    AAA nearest BBB -- and must do so after standardisation, which is why BBB is AAA's profile at
    triple the amplitude: magnitude must not decide co-dependency.
    """
    rng = np.random.default_rng(3)
    shared = rng.normal(size=24)
    other = rng.normal(size=24)
    genes = ["AAA", "BBB", "CCC", "DDD"]
    profiles = np.stack([shared, shared * 3.0, -shared, other])
    source = DepMapCoDependency(_pie_source(tmp_path, genes, profiles), dim=3).fit()

    vectors = {g: v for g, v in zip(genes, source.embed(genes), strict=True)}

    def cosine(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    assert cosine(vectors["AAA"], vectors["BBB"]) > 0.99, "amplitude changed the embedding"
    assert cosine(vectors["AAA"], vectors["CCC"]) < -0.99, "anti-correlation was not preserved"
    assert abs(cosine(vectors["AAA"], vectors["DDD"])) < 0.5


def test_depmap_refuses_a_source_indexed_the_wrong_way(tmp_path) -> None:
    """A cell-line-indexed file transposed silently would correlate lines, not genes.

    That would still produce vectors of the right shape and train without complaint, which is the
    failure mode worth refusing loudly.
    """
    directory = _pie_source(tmp_path, ["AAA", "BBB"], np.ones((2, 4)), index="cell_line")
    with pytest.raises(ValueError, match="indexed by"):
        DepMapCoDependency(directory, dim=2).fit()


def test_depmap_drops_genes_with_no_variation_across_lines(tmp_path) -> None:
    """A flat profile carries no co-dependency signal and must not be divided by zero."""
    genes = ["FLAT", "REAL"]
    profiles = np.stack([np.full(12, 0.7), np.random.default_rng(0).normal(size=12)])
    source = DepMapCoDependency(_pie_source(tmp_path, genes, profiles), dim=2).fit()
    assert source.covers(["FLAT", "REAL"]).tolist() == [False, True]


def test_depmap_coverage_and_embedding_agree(tmp_path) -> None:
    """`covers` and `embed` must never disagree: one masks the token, the other fills it."""
    genes = ["AAA", "BBB"]
    profiles = np.random.default_rng(1).normal(size=(2, 10))
    source = DepMapCoDependency(_pie_source(tmp_path, genes, profiles), dim=2).fit()
    asked = ["AAA", "BBB", "NEVER_SCREENED"]
    covered = source.covers(asked)
    embedded = source.embed(asked)
    for row, is_covered in enumerate(covered):
        has_vector = bool(np.abs(embedded[row]).sum() > 0)
        assert has_vector == bool(is_covered), f"{asked[row]} disagrees between covers and embed"
