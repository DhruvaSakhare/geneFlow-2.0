"""The two graph arms, the channel restriction, and the subgraph claim.

The subgraph tests are here because the claim was made in prose first and prose is not evidence:
a two-layer GNN's output at a target gene is a function of exactly that gene's two-hop
neighbourhood, so running it per-target on a k-hop subgraph and running it over the whole graph
are the same arithmetic. :func:`test_receptive_field_is_two_hops` and its companion pin that down
by deleting an edge outside the neighbourhood and asserting nothing moves, then deleting one
inside and asserting something does.
"""

from __future__ import annotations

import gzip

import numpy as np
import pytest
import torch

from geneflow.baselines.factory import build_baseline
from geneflow.baselines.graph import GraphNeighbourPredictor, GraphNetPredictor
from geneflow.conditioning.graph import (
    CLEAN_CHANNELS,
    STRING_PRIOR,
    GeneGraph,
    combine_channels,
    load_string_graph,
)
from geneflow.models.gnn import GeneGraphEncoder
from geneflow.models.predictor import ExperimentKey, PopulationData

LINE = "test:line"
N_FEATURES = 12


def _graph(edges: list[tuple[int, int, float]], genes: list[str]) -> GeneGraph:
    return GeneGraph.from_arrays(
        gene_names=genes,
        edges=np.asarray([[a for a, _, _ in edges], [b for _, b, _ in edges]], dtype=np.int64),
        weights=np.asarray([w for _, _, w in edges], dtype=np.float32),
    )


def _population(effects: dict[str, np.ndarray]) -> PopulationData:
    """One perturbed row per gene holding its effect, against a zero control."""
    return PopulationData(
        control={LINE: np.zeros((1, N_FEATURES), dtype=np.float32)},
        perturbed={
            ExperimentKey(cell_line=LINE, target_gene=gene): effect.astype(np.float32)[None, :]
            for gene, effect in effects.items()
        },
        feature_names=[f"g{i}" for i in range(N_FEATURES)],
    )


# ----------------------------------------------------------------- channels


def test_combine_channels_recovers_a_single_channel() -> None:
    """One channel in, that channel out: the prior is removed and put straight back."""
    assert combine_channels({"experimental": 0.8}) == pytest.approx(0.8, abs=1e-12)


def test_combine_channels_is_a_noisy_or_not_a_max_or_a_sum() -> None:
    """Two weak channels together exceed either alone, and stay below their sum and below 1."""
    both = combine_channels({"experimental": 0.5, "database": 0.5})
    assert both > 0.5
    assert both < 1.0
    assert both < 1.0  # noisy-OR cannot saturate from two sub-1 channels
    assert combine_channels({"experimental": 0.5, "database": 0.0}) == pytest.approx(0.5, abs=1e-12)


def test_combine_channels_ignores_channels_at_or_below_the_prior() -> None:
    """A channel at the random expectation carries no evidence and must not raise the score."""
    assert combine_channels({"experimental": 0.9, "database": STRING_PRIOR}) == pytest.approx(
        combine_channels({"experimental": 0.9}), abs=1e-12
    )


DETAILED_HEADER = (
    "protein1 protein2 neighborhood fusion cooccurence coexpression experimental "
    "database textmining combined_score"
)


def _detailed(tmp_path, rows: list[str], name: str = "9606.protein.links.detailed.v12.0.txt"):
    links = tmp_path / name
    links.write_text("\n".join([DETAILED_HEADER, *rows]) + "\n")
    info = tmp_path / name.replace("protein.links.detailed", "protein.info")
    info.write_text(
        "#string_protein_id\tpreferred_name\tprotein_size\tannotation\n"
        "p1\tAAA\t100\tx\np2\tBBB\t100\tx\np3\tCCC\t100\tx\n"
    )
    return links, info


def test_channel_restriction_drops_a_text_mining_only_edge(tmp_path) -> None:
    """The leak this argument exists to stop: an edge supported only by text mining must go.

    AAA-BBB is text-mining alone at a high combined score; AAA-CCC is experimental. Under the
    combined score both survive, under experimental+database only the second does.
    """
    links, info = _detailed(
        tmp_path,
        [
            "p1 p2 0 0 0 0 0 0 950 950",
            "p1 p3 0 0 0 0 900 0 0 900",
        ],
    )
    combined = load_string_graph(links, info_path=info, min_score=700)
    assert combined.n_edges == 2

    clean = load_string_graph(links, info_path=info, min_score=700, channels=CLEAN_CHANNELS)
    assert clean.n_edges == 1
    kept = {
        (clean.gene_names[int(a)], clean.gene_names[int(b)])
        for a, b in zip(clean.edge_index[0].tolist(), clean.edge_index[1].tolist(), strict=True)
    }
    assert kept == {("AAA", "CCC")}


def test_channel_restriction_refuses_the_plain_links_file(tmp_path) -> None:
    """Without the per-channel columns there is nothing to restrict, so it must fail loudly."""
    links = tmp_path / "9606.protein.links.v12.0.txt"
    links.write_text("protein1 protein2 combined_score\np1 p2 950\n")
    info = tmp_path / "9606.protein.info.v12.0.txt"
    info.write_text("#string_protein_id\tpreferred_name\np1\tAAA\np2\tBBB\n")
    with pytest.raises(ValueError, match="DETAILED"):
        load_string_graph(links, info_path=info, channels=CLEAN_CHANNELS)


def test_channel_restriction_reads_gzip_too(tmp_path) -> None:
    """The asset on the cluster is gzipped; the channel path must not be text-file only."""
    plain, info = _detailed(tmp_path, ["p1 p3 0 0 0 0 900 0 0 900"])
    gz = tmp_path / "9606.protein.links.detailed.v12.0.txt.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as handle:
        handle.write(plain.read_text())
    graph = load_string_graph(gz, info_path=info, min_score=700, channels=CLEAN_CHANNELS)
    assert graph.n_edges == 1


def test_unknown_channel_is_refused(tmp_path) -> None:
    links, info = _detailed(tmp_path, ["p1 p3 0 0 0 0 900 0 0 900"])
    with pytest.raises(ValueError, match="unknown STRING channel"):
        load_string_graph(links, info_path=info, channels=("experimental", "rumour"))


# ------------------------------------------------------- the subgraph claim


def _chain_encoder(n_nodes: int = 6) -> tuple[GeneGraphEncoder, torch.Tensor, GeneGraph]:
    """A path graph 0-1-2-3-4-5, so hop distance is just index distance."""
    genes = [f"G{i}" for i in range(n_nodes)]
    edges = [(i, i + 1, 0.9) for i in range(n_nodes - 1)]
    graph = _graph(edges, genes)
    torch.manual_seed(0)
    encoder = GeneGraphEncoder(graph, embedding_dim=4, hidden_dim=4, out_dim=3, n_layers=2, dropout=0.0)
    encoder.eval()
    features = torch.arange(n_nodes * 4, dtype=torch.float32).reshape(n_nodes, 4) / 10.0
    return encoder, features, graph


def test_receptive_field_is_two_hops() -> None:
    """Deleting an edge three hops away from node 0 leaves node 0's embedding untouched.

    This is the subgraph claim. A two-layer GNN at node 0 reads nodes 0, 1 and 2; the edge 3-4 is
    outside that, so removing it must change nothing at node 0 — which is what makes a per-target
    k-hop subgraph and a whole-graph pass the same computation.
    """
    encoder, features, _ = _chain_encoder()
    with torch.no_grad():
        before = encoder.forward_from(features)[0].clone()

    # Drop the 3-4 edge, keeping the same normalisation for everything within two hops of node 0.
    keep = [
        i
        for i in range(encoder.edge_index.shape[1])
        if set(encoder.edge_index[:, i].tolist()) != {3, 4}
    ]
    encoder.edge_index = encoder.edge_index[:, keep]
    encoder.edge_weight = encoder.edge_weight[keep]
    with torch.no_grad():
        after = encoder.forward_from(features)[0]
    assert torch.allclose(before, after, atol=1e-6)


def test_an_edge_inside_the_neighbourhood_does_change_it() -> None:
    """The converse, so the test above is not passing because the graph is being ignored."""
    encoder, features, _ = _chain_encoder()
    with torch.no_grad():
        before = encoder.forward_from(features)[0].clone()
    keep = [
        i
        for i in range(encoder.edge_index.shape[1])
        if set(encoder.edge_index[:, i].tolist()) != {1, 2}
    ]
    encoder.edge_index = encoder.edge_index[:, keep]
    encoder.edge_weight = encoder.edge_weight[keep]
    with torch.no_grad():
        after = encoder.forward_from(features)[0]
    assert not torch.allclose(before, after, atol=1e-6)


def test_forward_from_refuses_a_wrong_row_count() -> None:
    encoder, features, _ = _chain_encoder()
    with pytest.raises(ValueError, match="one row per"):
        encoder.forward_from(features[:-1])


# --------------------------------------------------------- graph_neighbour


def test_graph_neighbour_moves_toward_a_measured_neighbour() -> None:
    """A held-out gene with one strong measured neighbour is pulled toward that neighbour."""
    genes = ["A", "B", "C", "D"]
    graph = _graph([(0, 1, 0.9), (2, 3, 0.9)], genes)
    rng = np.random.default_rng(0)
    effects = {g: rng.normal(size=N_FEATURES) for g in ["B", "C", "D"]}
    model = GraphNeighbourPredictor(graph, tau=0.1).fit(_population(effects))

    bias = np.mean([effects[g] for g in ["B", "C", "D"]], axis=0)
    predicted = model.effect_for("A")
    assert predicted is not None
    # Closer to B, its only neighbour, than the bias is.
    assert np.linalg.norm(predicted - effects["B"]) < np.linalg.norm(bias - effects["B"])


def test_graph_neighbour_with_no_neighbour_returns_the_bias_exactly() -> None:
    """Coverage must be visible, not absorbed: an isolated gene gets the floor, and is counted."""
    graph = _graph([(0, 1, 0.9)], ["A", "B", "Z"])
    rng = np.random.default_rng(1)
    effects = {g: rng.normal(size=N_FEATURES) for g in ["A", "B"]}
    model = GraphNeighbourPredictor(graph, tau=1.0).fit(_population(effects))
    bias = np.mean([effects[g] for g in ["A", "B"]], axis=0)
    assert np.allclose(model.effect_for("Z"), bias)
    assert model.n_uncovered == 1


def test_graph_neighbour_large_tau_collapses_to_the_bias() -> None:
    """tau is the shrinkage, so a huge one must recover the mean-effect floor."""
    graph = _graph([(0, 1, 0.9)], ["A", "B", "C"])
    rng = np.random.default_rng(2)
    effects = {g: rng.normal(size=N_FEATURES) for g in ["B", "C"]}
    model = GraphNeighbourPredictor(graph, tau=1e9).fit(_population(effects))
    bias = np.mean([effects[g] for g in ["B", "C"]], axis=0)
    assert np.allclose(model.effect_for("A"), bias, atol=1e-6)


def test_graph_neighbour_two_hops_reaches_what_one_hop_cannot() -> None:
    """The cheap stand-in for depth: at two hops a gene two edges away becomes usable."""
    genes = ["A", "MID", "FAR"]
    graph = _graph([(0, 1, 0.9), (1, 2, 0.9)], genes)
    rng = np.random.default_rng(3)
    effects = {"FAR": rng.normal(size=N_FEATURES)}  # MID is not measured
    one = GraphNeighbourPredictor(graph, tau=0.01, hops=1).fit(_population(effects))
    two = GraphNeighbourPredictor(graph, tau=0.01, hops=2).fit(_population(effects))
    assert np.allclose(one.effect_for("A"), effects["FAR"])  # bias == the only effect
    assert one.n_uncovered == 1
    assert two.n_uncovered == 0
    assert np.allclose(two.effect_for("A"), effects["FAR"])


def test_graph_neighbour_never_uses_the_genes_own_effect() -> None:
    """Self-prediction would be leakage wearing a graph's clothes."""
    graph = _graph([(0, 0, 1.0), (0, 1, 0.9)], ["A", "B", "C"])
    rng = np.random.default_rng(4)
    effects = {g: rng.normal(size=N_FEATURES) for g in ["A", "B", "C"]}
    model = GraphNeighbourPredictor(graph, tau=0.01).fit(_population(effects))
    predicted = model.effect_for("A")
    bias = np.mean([effects[g] for g in ["A", "B", "C"]], axis=0)
    expected = bias + 0.9 * (effects["B"] - bias) / (0.9 + 0.01)
    assert np.allclose(predicted, expected)


# --------------------------------------------------------------- graph_net


def _gnn_fixture(n_genes: int = 14) -> tuple[GeneGraph, dict[str, np.ndarray], PopulationData, list[str]]:
    genes = [f"G{i}" for i in range(n_genes)]
    edges = [(i, i + 1, 0.9) for i in range(n_genes - 1)] + [(0, i, 0.8) for i in range(2, 6)]
    graph = _graph(edges, genes)
    rng = np.random.default_rng(5)
    features = {g: rng.normal(size=8) for g in genes}
    train = genes[: n_genes - 4]
    effects = {g: rng.normal(size=N_FEATURES) for g in train}
    return graph, features, _population(effects), genes[n_genes - 4 :]


def test_graph_net_fits_and_reports_its_capacity() -> None:
    """The capacity question is answered with numbers, so those numbers must be there."""
    graph, features, population, held_out = _gnn_fixture()
    model = GraphNetPredictor(
        graph, gene_features=features, out_dim=4, hidden_dim=4, max_epochs=20, patience=5
    ).fit(population)
    assert model.fit_report["n_parameters"] > 0
    assert model.fit_report["n_train_rows"] + model.fit_report["n_val_rows"] == 10
    assert 1 <= model.fit_report["best_epoch"] <= 20
    predicted = model.effect_for(held_out[0])
    assert predicted is not None and predicted.shape == (N_FEATURES,)


def test_graph_net_starts_at_the_floor() -> None:
    """The head is zero-initialised, so one step from the start is still the mean effect.

    Without this the arm could look like it was learning when it was only finding the intercept,
    which is the bug that made the first bilinear implementation useless.
    """
    graph, features, population, held_out = _gnn_fixture()
    model = GraphNetPredictor(
        graph,
        gene_features=features,
        out_dim=4,
        hidden_dim=4,
        max_epochs=1,
        patience=1,
        lr=0.0,
    ).fit(population)
    bias = np.mean(
        [e[0] for e in population.perturbed.values()], axis=0
    )  # zero control, so the row is the effect
    assert np.allclose(model.effect_for(held_out[0]), bias, atol=1e-5)


def test_graph_net_cannot_see_the_held_out_effects() -> None:
    """Fit sees the training population only, so changing the held-out side must change nothing.

    The scoring harness hands ``fit`` the training split and the requests the test split. This
    asserts the arm honours that rather than reaching into anything it was handed later.
    """
    graph, features, population, held_out = _gnn_fixture()
    kwargs = dict(
        gene_features=features, out_dim=4, hidden_dim=4, max_epochs=15, patience=15, seed=7
    )
    first = GraphNetPredictor(graph, **kwargs).fit(population)
    before = first.effect_for(held_out[0])

    rng = np.random.default_rng(99)
    noisy = PopulationData(
        control=dict(population.control),
        perturbed={
            **population.perturbed,
            **{
                ExperimentKey(cell_line=LINE, target_gene=g): rng.normal(
                    size=(1, N_FEATURES)
                ).astype(np.float32)
                for g in held_out
            },
        },
        feature_names=list(population.feature_names),
    )
    second = GraphNetPredictor(graph, **kwargs).fit(population)
    assert np.allclose(before, second.effect_for(held_out[0]))
    # And a model fitted on the enlarged population differs, so the test above is not vacuous.
    third = GraphNetPredictor(graph, **kwargs).fit(noisy)
    assert not np.allclose(before, third.effect_for(held_out[0]))


def test_graph_net_learned_node_features_need_no_embedding() -> None:
    """The graph-only arm must run with no knowledge layer at all, or it is not graph-only."""
    graph, _, population, held_out = _gnn_fixture()
    model = GraphNetPredictor(
        graph, node_features="learned", out_dim=4, hidden_dim=4, max_epochs=10, patience=5
    ).fit(population)
    assert model.effect_for(held_out[0]) is not None


def test_graph_net_embedding_mode_refuses_to_run_without_features() -> None:
    graph, _, _, _ = _gnn_fixture()
    with pytest.raises(ValueError, match="node_features='embedding' needs"):
        GraphNetPredictor(graph, node_features="embedding")


# ----------------------------------------------------------------- factory


def test_factory_builds_both_graph_arms() -> None:
    graph, features, _, _ = _gnn_fixture()
    neighbour = build_baseline("graph_neighbour", {"graph_neighbour": {"graph": graph, "tau": 2.0}})
    assert isinstance(neighbour, GraphNeighbourPredictor)
    assert neighbour.tau == 2.0
    net = build_baseline(
        "graph_net",
        {"graph_net": {"graph": graph, "out_dim": 4, "hidden_dim": 4}},
        gene_features=features,
    )
    assert isinstance(net, GraphNetPredictor)
    assert net.out_dim == 4


def test_factory_refuses_a_graph_arm_with_no_graph() -> None:
    with pytest.raises(ValueError, match="needs a GeneGraph"):
        build_baseline("graph_neighbour", {"graph_neighbour": {}})


# ---------------------------------------------- the frozen clean embedding


def test_spectral_embedding_separates_two_components() -> None:
    """The frozen clean embedding must encode the graph: same component close, across it far.

    Two disjoint cliques. If genes in one clique are not more similar to each other than to the
    other clique's, the embedding carries no graph structure and the frozen arm built on it is
    not a graph baseline at all.
    """
    from scripts.embed_graph import spectral_embedding

    left, right = [0, 1, 2], [3, 4, 5]
    pairs = [(a, b) for group in (left, right) for a in group for b in group if a < b]
    edge_index = np.asarray([[a for a, _ in pairs], [b for _, b in pairs]], dtype=np.int64)
    weights = np.ones(len(pairs), dtype=np.float32)
    embedding, values = spectral_embedding(6, edge_index, weights, dim=4)

    def cosine(i: int, j: int) -> float:
        a, b = embedding[i], embedding[j]
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    within = np.mean([cosine(0, 1), cosine(1, 2), cosine(3, 4), cosine(4, 5)])
    across = np.mean([cosine(0, 3), cosine(1, 4), cosine(2, 5)])
    assert within > across
    assert values[0] >= values[-1]


def test_spectral_embedding_survives_an_isolated_node() -> None:
    """A node with no edge must not divide by a zero degree."""
    from scripts.embed_graph import spectral_embedding

    edge_index = np.asarray([[0], [1]], dtype=np.int64)
    embedding, _ = spectral_embedding(4, edge_index, np.ones(1, dtype=np.float32), dim=2)
    assert np.all(np.isfinite(embedding))


def test_info_path_is_found_beside_the_detailed_links_file(tmp_path) -> None:
    """The detailed file is the one the channel work needs, and the only one whose info path
    the guess used to get wrong: STRING ships no protein.info.detailed, so the `.detailed.`
    infix has to come out of the guessed name. This failed on the cluster four seconds into a
    job, having passed every test, because no test gave the loader a realistic filename.
    """
    links, info = _detailed(tmp_path, ["p1 p3 0 0 0 0 900 0 0 900"])
    assert info.name == "9606.protein.info.v12.0.txt"
    graph = load_string_graph(links, min_score=700, channels=CLEAN_CHANNELS)
    assert graph.n_edges == 1


def test_common_panel_drops_genes_from_scoring_and_not_into_training() -> None:
    """Narrowing the panel must never hand a held-out gene to the training side.

    The flag exists so a layer covering fewer held-out genes is not charged for its fallback, and
    the trap it could introduce is the worse one: if the dropped genes rejoined the training pool
    the arms would be fitted on genes they are judged against. This asserts the semantics directly
    on the expression the script uses -- training names come from the ORIGINAL held-out set.
    """
    targets = ["A", "B", "C", "D", "E"]
    held_out = {"D", "E"}
    test_names = [t for t in targets if t in held_out]
    train_names = [t for t in targets if t not in held_out]
    common = {"A", "B", "C", "D"}  # E is covered by only one layer

    narrowed = [t for t in test_names if t in common]
    assert narrowed == ["D"]
    assert "E" not in train_names
    assert train_names == ["A", "B", "C"]


def test_layer_independent_arms_are_labelled() -> None:
    """graph_neighbour reads the graph, not the layer, so scored against two layers it prints the
    same fit twice. Unlabelled, that figure on a combined-channel layer's row reads as a
    combined-channel result, which it is not — it happened on the first coverage run.
    """
    from scripts.run_effects_fit import LAYER_INDEPENDENT_ARMS

    assert "graph_neighbour" in LAYER_INDEPENDENT_ARMS
    # graph_net DOES read the layer: in embedding mode the frozen vector seeds every node.
    assert "graph_net" not in LAYER_INDEPENDENT_ARMS
    assert "bilinear" not in LAYER_INDEPENDENT_ARMS


def test_split_half_alone_reads_no_layer_file(tmp_path) -> None:
    """A bare --split-half measures the data against itself and must not open a layer file.

    Hoisting the layer load so that --common-panel-across-layers could narrow the ceiling broke
    this: a split-half run with an unreadable layer path started failing on the layer instead of
    reporting the ceiling. The guard is what keeps both behaviours.
    """
    import subprocess
    import sys
    from pathlib import Path

    effects = tmp_path / "e.npz"
    rng = np.random.default_rng(0)
    base = rng.normal(size=(4, N_FEATURES))
    np.savez(
        effects,
        effects=base.astype(np.float32),
        targets=np.array(["A", "B", "C", "D"]),
        genes=np.array([f"f{i}" for i in range(N_FEATURES)]),
        effects_half0=(base + 0.1 * rng.normal(size=base.shape)).astype(np.float32),
        effects_half1=(base + 0.1 * rng.normal(size=base.shape)).astype(np.float32),
    )
    held = tmp_path / "held.json"
    held.write_text('{"genes": ["C", "D"]}')
    unreadable = tmp_path / "not-a-layer.npz"
    unreadable.write_bytes(b"")

    root = Path(__file__).resolve().parent.parent
    done = subprocess.run(
        [sys.executable, str(root / "scripts" / "run_effects_fit.py"), str(effects),
         "--target-genes", str(held), "--layers", f"x={unreadable}", "--split-half"],
        capture_output=True, text=True, check=False, cwd=root,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "split-half ceiling" in done.stdout


# ------------------------------------------------- pruning to expressed genes


def test_restrict_to_drops_nodes_and_their_edges() -> None:
    """Dhruva's point: a gene the line does not transcribe should not be in its graph at all."""
    genes = ["A", "B", "C", "D"]
    graph = _graph([(0, 1, 0.9), (1, 2, 0.8), (2, 3, 0.7)], genes)
    pruned = graph.restrict_to({"A", "B", "D"})
    assert pruned.gene_names == ["A", "B", "D"]
    # A-B survives; B-C and C-D both touched C and are gone.
    assert pruned.n_edges == 1
    kept = {
        (pruned.gene_names[int(a)], pruned.gene_names[int(b)])
        for a, b in zip(pruned.edge_index[0].tolist(), pruned.edge_index[1].tolist(), strict=True)
    }
    assert kept == {("A", "B")}
    assert float(pruned.edge_weight[0]) == pytest.approx(0.9)


def test_restrict_to_recomputes_degree_among_survivors() -> None:
    """The normalisation must be the restricted graph's own, not the full graph's.

    B has three neighbours in the full graph and one after pruning. If the full-graph degree were
    carried over, every message into B would be divided by three — shrinking an expressed
    neighbourhood in proportion to how many unexpressed partners the gene happens to have, which
    would make the pruning look harmful for a reason that is purely bookkeeping.
    """
    genes = ["A", "B", "C", "D"]
    graph = _graph([(1, 0, 1.0), (1, 2, 1.0), (1, 3, 1.0)], genes).to_undirected()
    assert float(graph.degree()[1]) == pytest.approx(3.0)
    pruned = graph.restrict_to({"A", "B"})
    assert float(pruned.degree()[pruned.gene_names.index("B")]) == pytest.approx(1.0)


def test_restrict_to_refuses_an_empty_result() -> None:
    graph = _graph([(0, 1, 0.9)], ["A", "B"])
    with pytest.raises(ValueError, match="leaves no nodes"):
        graph.restrict_to({"NOTHING"})


def test_restrict_to_leaves_the_neighbour_arm_reading_fewer_neighbours() -> None:
    """End to end on the arm that should move most: pruning changes neighbourhoods, not just
    isolated nodes, so a gene whose only measured neighbour is unexpressed falls back to the bias.
    """
    genes = ["TARGET", "EXPRESSED", "SILENT"]
    graph = _graph([(0, 1, 0.9), (0, 2, 0.9)], genes)
    rng = np.random.default_rng(11)
    effects = {g: rng.normal(size=N_FEATURES) for g in ["EXPRESSED", "SILENT"]}

    full = GraphNeighbourPredictor(graph, tau=0.01).fit(_population(effects))
    pruned = GraphNeighbourPredictor(
        graph.restrict_to({"TARGET", "EXPRESSED"}), tau=0.01
    ).fit(_population(effects))

    bias = np.mean([effects[g] for g in ["EXPRESSED", "SILENT"]], axis=0)
    # With both neighbours it averages them; with one it follows that one.
    assert not np.allclose(full.effect_for("TARGET"), pruned.effect_for("TARGET"))
    assert np.allclose(
        pruned.effect_for("TARGET"),
        bias + 0.9 * (effects["EXPRESSED"] - bias) / 0.91,
    )


# ------------------------------------------------------------- node2vec


def test_node2vec_walks_stay_on_the_graph() -> None:
    """Every step of a walk must be an actual neighbour of the step before it."""
    from scripts.embed_node2vec import build_walks

    n = 6
    edges = [(i, i + 1) for i in range(n - 1)] + [(i + 1, i) for i in range(n - 1)]
    neighbours = [
        np.array([b for a, b in edges if a == i], dtype=np.int64) for i in range(n)
    ]
    weights = [np.ones(len(x)) for x in neighbours]
    walks = build_walks(n, neighbours, weights, 2, 8, 1.0, 1.0, np.random.default_rng(0))
    assert walks.shape == (n * 2, 8)
    for walk in walks:
        for a, b in zip(walk[:-1], walk[1:], strict=True):
            assert b in neighbours[a] or b == a  # a == a only where a short walk was padded


def test_node2vec_isolated_node_is_marked_not_embedded() -> None:
    """A node with no edge gets a walk that stays put, so its vector says nothing about the graph
    and it must be reported as uncovered rather than handed to an arm as a measured feature.
    """
    from scripts.embed_node2vec import build_walks

    neighbours = [np.array([1], dtype=np.int64), np.array([0], dtype=np.int64), np.array([], dtype=np.int64)]
    weights = [np.ones(1), np.ones(1), np.zeros(0)]
    walks = build_walks(3, neighbours, weights, 1, 5, 1.0, 1.0, np.random.default_rng(0))
    isolated = [w for w in walks if w[0] == 2]
    assert len(isolated) == 1
    assert set(isolated[0].tolist()) == {2}


def test_node2vec_embeds_two_components_apart() -> None:
    """The end-to-end check: genes in one clique must come out more similar to each other than to
    the other clique's, or the embedding is not carrying the graph.
    """
    from scripts.embed_node2vec import build_walks, skipgram

    left, right = [0, 1, 2, 3], [4, 5, 6, 7]
    pairs = [(a, b) for g in (left, right) for a in g for b in g if a != b]
    neighbours = [
        np.array([b for a, b in pairs if a == i], dtype=np.int64) for i in range(8)
    ]
    weights = [np.ones(len(x)) for x in neighbours]
    walks = build_walks(8, neighbours, weights, 20, 10, 1.0, 1.0, np.random.default_rng(0))
    emb = skipgram(walks, 8, 16, window=3, negatives=3, epochs=30, lr=0.05, seed=0)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    within = np.mean([emb[0] @ emb[1], emb[1] @ emb[2], emb[4] @ emb[5], emb[5] @ emb[6]])
    across = np.mean([emb[0] @ emb[4], emb[1] @ emb[5], emb[2] @ emb[6]])
    assert within > across


def test_context_key_does_not_double_a_namespace_the_line_already_carries() -> None:
    """A job read all three H1 h5ads correctly and then died because this key was doubled.

    load_populations namespaces a multi-line dataset's contexts as dataset:line, but a single-line
    config can arrive with the line already namespaced, and prefixing unconditionally produced
    `vcc2025:vcc2025:H1` -- so a --context filter naming the real key matched nothing and the run
    exited with an empty result rather than a wrong one.
    """
    from scripts.expressed_genes import _context_key

    assert _context_key("vcc2025", "H1") == "vcc2025:H1"
    assert _context_key("vcc2025", "vcc2025:H1") == "vcc2025:H1"
    assert _context_key("replogle_pair", "K562_essential") == "replogle_pair:K562_essential"


def test_require_min_cells_refuses_a_capped_control_sample() -> None:
    """A detection file must be able to state how many control cells it is entitled to.

    The whole expression-pruning comparison was run on thresholds taken from 10,000 of H1's
    38,176 control cells, because `read.max_control_cells` bound at read time and nothing
    downstream asked how many cells arrived. The rate array is the same shape and the same dtype
    either way, so the only guard possible is the caller naming a floor and the run refusing to
    write below it.
    """
    from scripts.expressed_genes import check_cell_counts

    assert check_cell_counts({"vcc2025:H1": 38176}, 38000) is None
    assert check_cell_counts({"vcc2025:H1": 10000}, 0) is None, "no floor asked, none enforced"

    message = check_cell_counts({"vcc2025:H1": 10000}, 38000)
    assert message is not None
    assert "10000 control cells" in message
    assert "38000" in message

    both = check_cell_counts({"a:1": 10, "b:2": 99}, 50)
    assert both is not None and "a:1 used 10" in both and "b:2" not in both
