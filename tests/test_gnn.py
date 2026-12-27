"""The graph conditioning source: the GNN over STRING, against the frozen SPACE baseline."""

from __future__ import annotations

import pytest
import torch

from geneflow.conditioning.gene_knowledge import SPACEEmbedding
from geneflow.conditioning.graph import GeneGraph, load_collectri_graph, load_string_graph
from geneflow.models.gnn import GeneGraphEncoder, GraphConv, symmetric_norm

GENES = ["AAA", "BBB", "CCC", "DDD", "EEE"]


@pytest.fixture
def graph() -> GeneGraph:
    # A path AAA-BBB-CCC-DDD plus an isolated EEE, so coverage and degree both have something
    # to say.
    edges = torch.tensor([[0, 1, 2], [1, 2, 3]])
    weights = torch.tensor([0.9, 0.8, 0.7])
    return GeneGraph(gene_names=GENES, edge_index=edges, edge_weight=weights)


# --------------------------------------------------------------------------- graph


def test_graph_validates_edge_shape() -> None:
    with pytest.raises(ValueError, match="edge_index"):
        GeneGraph(GENES, torch.zeros(3, 4, dtype=torch.long), torch.ones(4))


def test_graph_validates_weight_count() -> None:
    with pytest.raises(ValueError, match="edge_weight"):
        GeneGraph(GENES, torch.zeros(2, 4, dtype=torch.long), torch.ones(3))


def test_graph_rejects_out_of_range_node() -> None:
    with pytest.raises(ValueError, match="beyond gene_names"):
        GeneGraph(["A", "B"], torch.tensor([[0], [7]]), torch.ones(1))


def test_index_of_marks_absent_genes(graph: GeneGraph) -> None:
    assert graph.index_of(["CCC", "NOPE"]).tolist() == [2, -1]


def test_self_loops_and_degree(graph: GeneGraph) -> None:
    looped = graph.add_self_loops()
    assert looped.n_edges == graph.n_edges + graph.n_genes
    # The isolated node has no degree until it gets its self-loop.
    assert float(graph.degree()[4]) == 0.0
    assert float(looped.degree()[4]) == 1.0


def test_to_undirected_doubles_edges() -> None:
    directed = GeneGraph(GENES, torch.tensor([[0], [1]]), torch.ones(1), directed=True)
    undirected = directed.to_undirected()
    assert undirected.n_edges == 2
    assert not undirected.directed
    assert undirected.to_undirected() is undirected  # idempotent


def test_an_undirected_edge_list_still_needs_symmetrising() -> None:
    """An edge list names each pair once; without this, messages flow only one way."""
    graph = GeneGraph(GENES, torch.tensor([[0], [1]]), torch.ones(1))
    assert not graph.symmetrised
    assert graph.to_undirected().n_edges == 2


def test_symmetric_norm_downweights_hubs() -> None:
    """A hub's edges must not drown its neighbours' own signal."""
    hub = (
        GeneGraph(
            gene_names=["HUB", "A", "B", "C"],
            edge_index=torch.tensor([[0, 0, 0, 1], [1, 2, 3, 2]]),
            edge_weight=torch.ones(4),
        )
        .to_undirected()
        .add_self_loops()
    )
    normalised = symmetric_norm(hub)
    degree = hub.degree()
    assert float(degree[0]) > float(degree[1])
    # The edge leaving the hub is damped relative to the edge between two low-degree nodes.
    assert float(normalised[0]) < float(normalised[3])


def test_collectri_loader_refuses_to_invent_a_network(tmp_path) -> None:
    """CollecTRI is still a stub, and should say so rather than return an empty graph."""
    with pytest.raises(NotImplementedError):
        load_collectri_graph(tmp_path / "missing.txt")


def test_string_loader_needs_the_protein_info_table(tmp_path) -> None:
    """STRING's links file names proteins by Ensembl id, never by symbol.

    Without the info table there is no way to get symbols at all, and the failure must be loud:
    a loader that quietly produced a graph keyed by protein id would build a network whose nodes
    never match any gene on our axis, and the GNN would train on it without complaint.
    """
    links = tmp_path / "9606.protein.links.v12.0.txt"
    links.write_text("protein1 protein2 combined_score\n9606.ENSP1 9606.ENSP2 900\n")
    with pytest.raises(FileNotFoundError, match="protein.info"):
        load_string_graph(links)


def test_string_loader_builds_a_graph_and_rescales_scores(tmp_path) -> None:
    """The combined score becomes an edge weight in (0, 1], keeping its ordering."""
    (tmp_path / "9606.protein.info.v12.0.txt").write_text(
        "#string_protein_id\tpreferred_name\tprotein_size\tannotation\n"
        "9606.ENSP1\tAAA\t100\tx\n9606.ENSP2\tBBB\t100\tx\n9606.ENSP3\tCCC\t100\tx\n"
    )
    links = tmp_path / "9606.protein.links.v12.0.txt"
    links.write_text(
        "protein1 protein2 combined_score\n"
        "9606.ENSP1 9606.ENSP2 900\n"
        "9606.ENSP2 9606.ENSP3 750\n"
        "9606.ENSP1 9606.ENSP3 400\n"  # below the threshold, must be dropped
    )
    built = load_string_graph(links, gene_names=["AAA", "BBB", "CCC"], min_score=700)
    assert built.n_edges == 2, "the 400-score edge should have been dropped"
    weights = sorted(float(w) for w in built.edge_weight)
    assert weights == pytest.approx([0.75, 0.9])


def test_string_loader_drops_proteins_off_the_given_gene_axis(tmp_path) -> None:
    """A gene the caller's panel does not carry must not be added as a new node.

    Silently widening the axis would give the GNN rows that no cell ever provides expression for,
    and the mismatch would not surface until a shape error somewhere far away.
    """
    (tmp_path / "9606.protein.info.v12.0.txt").write_text(
        "#string_protein_id\tpreferred_name\n9606.ENSP1\tAAA\n9606.ENSP2\tBBB\n"
    )
    links = tmp_path / "9606.protein.links.v12.0.txt"
    links.write_text("protein1 protein2 combined_score\n9606.ENSP1 9606.ENSP2 900\n")
    with pytest.raises(ValueError, match="no edges survived"):
        load_string_graph(links, gene_names=["AAA", "ZZZ"], min_score=700)


# --------------------------------------------------------------------------- conv


def test_conv_shapes(graph: GeneGraph) -> None:
    prepared = graph.to_undirected().add_self_loops()
    conv = GraphConv(6, 4)
    out = conv(torch.randn(graph.n_genes, 6), prepared.edge_index, symmetric_norm(prepared))
    assert out.shape == (graph.n_genes, 4)


def test_conv_actually_passes_messages(graph: GeneGraph) -> None:
    """Changing a neighbour's features must change a node's output, or nothing is propagating."""
    conv = GraphConv(6, 4)
    conv.eval()
    prepared = graph.to_undirected().add_self_loops()
    features = torch.randn(graph.n_genes, 6)
    before = conv(features, prepared.edge_index, symmetric_norm(prepared))

    altered = features.clone()
    altered[0] += 10.0  # AAA is BBB's only non-self neighbour
    after = conv(altered, prepared.edge_index, symmetric_norm(prepared))
    assert not torch.allclose(before[1], after[1])
    assert torch.allclose(before[4], after[4])  # EEE is isolated, nothing reaches it


# --------------------------------------------------------------------------- encoder


def _encoder(graph: GeneGraph, n_layers: int = 2) -> GeneGraphEncoder:
    return GeneGraphEncoder(
        graph, embedding_dim=8, hidden_dim=8, out_dim=6, n_layers=n_layers, dropout=0.0
    )


def test_encoder_embeds_every_gene(graph: GeneGraph) -> None:
    assert _encoder(graph)().shape == (graph.n_genes, 6)


def test_encoder_requires_at_least_one_hop(graph: GeneGraph) -> None:
    with pytest.raises(ValueError, match="n_layers"):
        _encoder(graph, n_layers=0)


def test_embed_genes_reports_coverage(graph: GeneGraph) -> None:
    encoder = _encoder(graph)
    embeddings, covered = encoder.embed_genes(["AAA", "NOT_IN_STRING", "DDD"])
    assert embeddings.shape == (3, 6)
    assert covered.tolist() == [True, False, True]
    # An uncovered gene is zero, not some arbitrary row of the table.
    assert torch.allclose(embeddings[1], torch.zeros(6))


def test_embeddings_are_trainable(graph: GeneGraph) -> None:
    """The point of the GNN: gradients from the loss reach the gene representation."""
    encoder = _encoder(graph)
    embeddings, _ = encoder.embed_genes(["AAA", "DDD"])
    embeddings.sum().backward()
    assert encoder.node_embedding.weight.grad is not None
    assert float(encoder.node_embedding.weight.grad.abs().sum()) > 0.0


def test_neighbourhood_structure_reaches_the_embedding(graph: GeneGraph) -> None:
    """Two hops from AAA must reach CCC, so perturbing CCC's node vector moves AAA."""
    encoder = _encoder(graph)
    encoder.eval()
    before, _ = encoder.embed_genes(["AAA"])
    with torch.no_grad():
        encoder.node_embedding.weight[2] += 5.0
    after, _ = encoder.embed_genes(["AAA"])
    assert not torch.allclose(before, after)


def test_coverage_helper(graph: GeneGraph) -> None:
    assert _encoder(graph).coverage(["EEE", "ZZZ"]).tolist() == [True, False]


# --------------------------------------------------------------------------- SPACE baseline


def test_space_is_the_frozen_control() -> None:
    source = SPACEEmbedding(dim=16)
    assert source.name == "space"
    assert source.key_kind == "target_gene"
    # Nothing loaded yet: zero rows, and coverage says so rather than pretending.
    assert source.embed(["AAA", "BBB"]).shape == (2, 16)
    assert not source.covers(["AAA"]).any()


def test_space_refuses_to_invent_vectors() -> None:
    # The loader is implemented now (see tests/test_assembler.py), so an absent asset fails by
    # name rather than by stub; either way it never returns invented vectors.
    with pytest.raises(FileNotFoundError, match="SPACE"):
        SPACEEmbedding(embeddings="nowhere.npz").load()
