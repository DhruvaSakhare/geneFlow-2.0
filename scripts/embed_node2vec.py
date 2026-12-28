#!/usr/bin/env python
"""node2vec over a gene graph, as a frozen per-gene vector for the closed-form arms.

Two reasons this is worth having rather than only the spectral embedding in ``embed_graph.py``.

**``string64.npz`` has no provenance file.** The tree calls it a node2vec embedding of STRING v12 at
a combined score of 400, and nothing written next to the asset says so. A node2vec embedding of a
graph whose channels, threshold, dimension and seed we chose ourselves is the control that makes
the comparison interpretable: if a frozen vector we built from clean channels behaves like
``string64``, the asset is what the tree claims and the channel difference is the whole story; if
it does not, something else about that file matters and the write-up cannot lean on it.

**It is unsupervised, so there is no leak surface.** The walks see the graph and nothing else --
no effect, no held-out gene, no split. The leakage question that governs the knowledge layers does
not arise, which is what makes it safe to fit once over the whole graph and reuse across folds.

Implemented here rather than pulled in: node2vec is biased random walks plus skip-gram with
negative sampling, which is a few dozen lines against a dependency that would have to be installed
in the cluster venv. The bias is Grover and Leskovec's: ``p`` penalises stepping straight back,
``q`` sets how far the walk strays from its neighbourhood (``q < 1`` explores outward,
``q > 1`` stays local). Walks are weighted by edge confidence, since STRING's scores are
confidences and throwing them away at the threshold discards most of what the file says.

    python scripts/embed_node2vec.py \\
        --links /work3/s225191/vcc/data/string/9606.protein.links.detailed.v12.0.txt.gz \\
        --channels experimental database --min-score 700 --dim 64 \\
        --out /work3/s225191/geneflow2/data/string_clean_n2v64.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("embed_node2vec")


def build_walks(
    n_nodes: int,
    neighbours: list[np.ndarray],
    weights: list[np.ndarray],
    walks_per_node: int,
    walk_length: int,
    p: float,
    q: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Second-order biased random walks, shape ``(n_nodes * walks_per_node, walk_length)``.

    A node with no neighbours yields a walk that stays put; its vector then carries nothing about
    the graph, which is correct and is why the caller marks it as uncovered rather than keeping it.
    """
    walks = np.empty((n_nodes * walks_per_node, walk_length), dtype=np.int64)
    row = 0
    for _ in range(walks_per_node):
        for start in rng.permutation(n_nodes):
            walk = [int(start)]
            while len(walk) < walk_length:
                current = walk[-1]
                options, confidence = neighbours[current], weights[current]
                if not len(options):
                    break
                if len(walk) == 1:
                    probability = confidence
                else:
                    previous = walk[-2]
                    back = options == previous
                    # 1/p on the step back, 1/q on a step away from the previous node's
                    # neighbourhood, 1 on a step that stays inside it.
                    adjacency = np.isin(options, neighbours[previous], assume_unique=False)
                    probability = np.where(
                        back, confidence / p, np.where(adjacency, confidence, confidence / q)
                    )
                total = probability.sum()
                if total <= 0:
                    break
                walk.append(int(rng.choice(options, p=probability / total)))
            if len(walk) < walk_length:  # pad a short walk with its own last node
                walk += [walk[-1]] * (walk_length - len(walk))
            walks[row] = walk
            row += 1
    return walks[:row]


def skipgram(
    walks: np.ndarray,
    n_nodes: int,
    dim: int,
    window: int,
    negatives: int,
    epochs: int,
    lr: float,
    seed: int,
) -> np.ndarray:
    """Skip-gram with negative sampling over the walks; returns ``(n_nodes, dim)``."""
    import torch

    torch.manual_seed(seed)
    centre = torch.nn.Embedding(n_nodes, dim)
    context = torch.nn.Embedding(n_nodes, dim)
    # Both tables start small and random. word2vec zeroes the context table, which is fine at
    # corpus scale but leaves the first gradient on the centre table at exactly zero, and on a
    # graph of a few thousand nodes that start costs more than it saves.
    torch.nn.init.normal_(centre.weight, std=0.1)
    torch.nn.init.normal_(context.weight, std=0.1)
    optimiser = torch.optim.Adam(list(centre.parameters()) + list(context.parameters()), lr=lr)

    # Pairs are built once: the walks do not change between epochs, and rebuilding them per epoch
    # was most of the runtime in the first version.
    pairs: list[tuple[int, int]] = []
    for walk in walks:
        for i, node in enumerate(walk):
            lo, hi = max(0, i - window), min(len(walk), i + window + 1)
            for j in range(lo, hi):
                if j != i and walk[j] != node:
                    pairs.append((int(node), int(walk[j])))
    if not pairs:
        raise ValueError("the walks produced no co-occurring pairs; the graph has no edges")
    as_tensor = torch.tensor(pairs, dtype=torch.long)
    logger.info("%d walks -> %d pairs", len(walks), len(as_tensor))

    # Unigram^0.75, the usual negative-sampling distribution: it over-samples rare nodes relative
    # to frequency, so a hub does not supply nearly every negative.
    frequency = np.bincount(as_tensor[:, 1].numpy(), minlength=n_nodes).astype(np.float64)
    noise = torch.tensor(frequency**0.75 / max((frequency**0.75).sum(), 1e-12))

    generator = torch.Generator().manual_seed(seed)
    batch = 8192
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(as_tensor), generator=generator)
        total = 0.0
        for start in range(0, len(order), batch):
            rows = as_tensor[order[start : start + batch]]
            u, v = centre(rows[:, 0]), context(rows[:, 1])
            positive = torch.nn.functional.logsigmoid((u * v).sum(-1))
            drawn = torch.multinomial(
                noise, rows.shape[0] * negatives, replacement=True, generator=generator
            ).view(rows.shape[0], negatives)
            negative = torch.nn.functional.logsigmoid(
                -(u.unsqueeze(1) * context(drawn)).sum(-1)
            ).sum(-1)
            loss = -(positive + negative).mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * rows.shape[0]
        logger.info("epoch %d/%d: loss %.4f", epoch, epochs, total / len(as_tensor))
    # The two tables are the two halves of one factorisation, and skip-gram makes a centre vector
    # resemble its neighbours' CONTEXT vectors rather than their centre vectors. Reading the centre
    # table alone therefore reflects graph structure only indirectly, which on a graph of a few
    # thousand nodes is visibly weaker. Their sum is the usual remedy and is what is returned.
    together = centre.weight.detach() + context.weight.detach()
    return together.cpu().numpy().astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--links", required=True)
    parser.add_argument("--info", default=None)
    parser.add_argument("--channels", nargs="+", default=["experimental", "database"])
    parser.add_argument("--min-score", type=int, default=700)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--walks-per-node", type=int, default=10)
    parser.add_argument("--walk-length", type=int, default=40)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--negatives", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--p", type=float, default=1.0, help="return parameter")
    parser.add_argument("--q", type=float, default=1.0, help="in-out parameter")
    parser.add_argument(
        "--expressed",
        default=None,
        help="an .npz from scripts/expressed_genes.py; prunes the graph to genes detected in that "
        "line's controls before the walks, so the walks never traverse a gene the line does not "
        "transcribe",
    )
    parser.add_argument("--expressed-context", default=None)
    parser.add_argument("--min-detection", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    configure_logging()

    from geneflow.conditioning.graph import load_string_graph

    channels = None if list(args.channels) == ["combined"] else tuple(args.channels)
    graph = load_string_graph(
        args.links, min_score=args.min_score, info_path=args.info, channels=channels
    ).to_undirected()
    logger.info("graph: %d nodes, %d edges", graph.n_genes, graph.n_edges)

    if args.expressed:
        with np.load(args.expressed, allow_pickle=False) as stored:
            contexts = [k[len("rate__"):] for k in stored.files if k.startswith("rate__")]
            context = args.expressed_context or (contexts[0] if len(contexts) == 1 else None)
            if context not in contexts:
                raise SystemExit(
                    f"name a context with --expressed-context; {args.expressed} holds "
                    f"{sorted(contexts)}"
                )
            axis = [str(g) for g in stored["genes"]]
            rate = stored[f"rate__{context}"]
        expressed = {g for g, r in zip(axis, rate, strict=True) if r > args.min_detection}
        before = (graph.n_genes, graph.n_edges)
        graph = graph.restrict_to(expressed)
        logger.info(
            "restricted to %s above %.0f%%: %d -> %d nodes, %d -> %d edges",
            context,
            100 * args.min_detection,
            before[0],
            graph.n_genes,
            before[1],
            graph.n_edges,
        )

    source = graph.edge_index[0].numpy()
    destination = graph.edge_index[1].numpy()
    weight = graph.edge_weight.numpy().astype(np.float64)
    order = np.argsort(source, kind="stable")
    source, destination, weight = source[order], destination[order], weight[order]
    bounds = np.searchsorted(source, np.arange(graph.n_genes + 1))
    neighbours = [destination[bounds[i] : bounds[i + 1]] for i in range(graph.n_genes)]
    weights = [weight[bounds[i] : bounds[i + 1]] for i in range(graph.n_genes)]
    have = np.array([len(n) > 0 for n in neighbours])
    logger.info("%d of %d nodes have at least one neighbour", int(have.sum()), graph.n_genes)

    rng = np.random.default_rng(args.seed)
    walks = build_walks(
        graph.n_genes,
        neighbours,
        weights,
        args.walks_per_node,
        args.walk_length,
        args.p,
        args.q,
        rng,
    )
    embedding = skipgram(
        walks,
        graph.n_genes,
        args.dim,
        args.window,
        args.negatives,
        args.epochs,
        args.lr,
        args.seed,
    )
    # L2-normalised, as the other layers are, so the ridge penalty means the same thing across them.
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    embedding = embedding / np.maximum(norms, 1e-12)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, emb=embedding, genes=np.array(graph.gene_names), have=have)
    out.with_suffix(".provenance.json").write_text(
        json.dumps(
            {
                "method": "node2vec: biased random walks + skip-gram with negative sampling",
                "links": str(args.links),
                "channels": list(args.channels),
                "min_score": args.min_score,
                "dim": args.dim,
                "walks_per_node": args.walks_per_node,
                "walk_length": args.walk_length,
                "window": args.window,
                "negatives": args.negatives,
                "epochs": args.epochs,
                "p": args.p,
                "q": args.q,
                "seed": args.seed,
                "expressed": args.expressed,
                "expressed_context": args.expressed_context,
                "min_detection": args.min_detection if args.expressed else None,
                "n_nodes": graph.n_genes,
                "n_edges": graph.n_edges,
                "n_with_edges": int(have.sum()),
            },
            indent=2,
        )
    )
    logger.info("wrote %s: %d x %d", out, *embedding.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
