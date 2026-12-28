#!/usr/bin/env python
"""A frozen gene embedding from a graph, in the same layout as the other knowledge layers.

``string64.npz`` — the frozen STRING embedding every table in this project has used — was not
built here, and the tree records only that it is STRING v12 at a **combined** score of 400. The
combined score includes text-mining and co-expression by construction, and the Perturb-seq
atlases this project scores against are in both of those: the literature reports the screens, and
the expression compendia contain them. An edge resting on those channels can therefore encode the
very measurement the model is asked to predict.

So a GNN restricted to the experimental and database channels cannot honestly be compared against
``string64``: the graph would be clean and the embedding would not, and the frozen arm would be
competing with information the graph arm was denied. This script builds the frozen embedding from
the same channel-restricted graph the GNN reads, so that the comparison is about message passing
against a frozen vector, which is the question, and not about which one was allowed to see the
answer.

The embedding is the spectral one: the leading eigenvectors of the symmetrically normalised
adjacency with self-loops, each scaled by the square root of its eigenvalue, so that an inner
product between two gene vectors approximates their diffusion similarity on the graph. It is not
node2vec — node2vec samples random walks and would need its own hyperparameters and its own seed
variance — and the point here is a *reference* frozen summary of a known graph, not a competitive
embedding method. Stated plainly in the write-up: the frozen arm is a spectral embedding of the
clean graph, and ``string64`` is reported beside it as the leaky incumbent.

    python scripts/embed_graph.py \\
        --links /work3/s225191/vcc/data/string/9606.protein.links.detailed.v12.0.txt.gz \\
        --channels experimental database --min-score 700 --dim 64 \\
        --out /work3/s225191/geneflow2/data/string_clean64.npz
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

logger = get_logger("embed_graph")


def spectral_embedding(
    n_nodes: int,
    edge_index: np.ndarray,
    edge_weight: np.ndarray,
    dim: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """``(embedding, eigenvalues)`` from the symmetrically normalised adjacency with self-loops.

    Self-loops are added before normalisation so an isolated node keeps a finite vector rather
    than dividing by a zero degree, and the normalisation is the same ``w / sqrt(d_i d_j)`` the
    GNN uses, so the two arms are reading the graph through the same lens.

    Returns the eigenvalues as well, because a spectrum that decays to nothing by the 64th
    component says the width is already past what the graph supports, and that belongs in the
    write-up rather than being left as an assumption.
    """
    from scipy.sparse import coo_matrix, eye
    from scipy.sparse.linalg import eigsh

    adjacency = coo_matrix(
        (edge_weight, (edge_index[0], edge_index[1])), shape=(n_nodes, n_nodes)
    )
    # Symmetrise by taking the elementwise maximum rather than the sum: a links file names each
    # association once, and adding a matrix to its transpose would double any pair that happened
    # to be listed in both directions while leaving the rest single.
    adjacency = adjacency.maximum(adjacency.T).tocsr()
    adjacency = adjacency + eye(n_nodes, format="csr")
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inv_sqrt = 1.0 / np.sqrt(np.maximum(degree, 1e-12))
    from scipy.sparse import diags

    scale = diags(inv_sqrt)
    normalised = (scale @ adjacency @ scale).tocsr()

    k = min(dim, n_nodes - 2)
    rng = np.random.default_rng(seed)
    values, vectors = eigsh(
        normalised, k=k, which="LA", v0=rng.normal(size=n_nodes), tol=1e-6
    )
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    embedding = vectors * np.sqrt(np.maximum(values, 0.0))[None, :]
    if k < dim:
        embedding = np.pad(embedding, ((0, 0), (0, dim - k)))
        values = np.pad(values, (0, dim - k))
    return embedding.astype(np.float32), values.astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--links", required=True, help="STRING links file")
    parser.add_argument("--info", default=None, help="STRING protein.info; found beside links")
    parser.add_argument(
        "--channels",
        nargs="+",
        default=["experimental", "database"],
        help="evidence channels to keep; 'combined' uses STRING's own combined score and accepts "
        "the text-mining and co-expression leak",
    )
    parser.add_argument("--min-score", type=int, default=700)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    configure_logging()

    from geneflow.conditioning.graph import load_string_graph

    channels = None if list(args.channels) == ["combined"] else tuple(args.channels)
    graph = load_string_graph(
        args.links, min_score=args.min_score, info_path=args.info, channels=channels
    )
    logger.info("graph: %d nodes, %d edges", graph.n_genes, graph.n_edges)

    embedding, values = spectral_embedding(
        graph.n_genes,
        graph.edge_index.numpy(),
        graph.edge_weight.numpy(),
        dim=args.dim,
        seed=args.seed,
    )

    # `have` is False for a node with no edge but a self-loop: its row is the self-loop alone and
    # carries nothing about the graph, so counting it as coverage is how a layer with a slice of
    # its genes missing gets reported as complete.
    degree = np.zeros(graph.n_genes, dtype=np.float64)
    np.add.at(degree, graph.edge_index[1].numpy(), graph.edge_weight.numpy().astype(np.float64))
    np.add.at(degree, graph.edge_index[0].numpy(), graph.edge_weight.numpy().astype(np.float64))
    have = degree > 0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        emb=embedding,
        genes=np.array(graph.gene_names),
        have=have,
        eigenvalues=values,
    )
    logger.info(
        "wrote %s: %d x %d, %d of %d genes with an edge; spectrum %.3f -> %.3f over %d components",
        out,
        *embedding.shape,
        int(have.sum()),
        graph.n_genes,
        float(values[0]),
        float(values[-1]),
        len(values),
    )
    provenance = out.with_suffix(".provenance.json")
    provenance.write_text(
        json.dumps(
            {
                "links": str(args.links),
                "channels": list(args.channels),
                "min_score": args.min_score,
                "dim": args.dim,
                "seed": args.seed,
                "n_nodes": graph.n_genes,
                "n_edges": graph.n_edges,
                "n_with_edges": int(have.sum()),
                "method": "spectral: eigenvectors of D^-1/2 (A+I) D^-1/2, scaled by sqrt(lambda)",
            },
            indent=2,
        )
    )
    logger.info("wrote %s — string64.npz has no such file, which is why its channels are unknown", provenance)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
