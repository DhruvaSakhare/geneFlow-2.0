"""A GNN over the gene-gene graph, producing the target-gene conditioning embedding.

The precomputed STRING embedding (node2vec) is a fixed vector per gene: whatever the graph said
in isolation, frozen before the flow ever sees it. This module instead passes messages over the
same graph and is trained with the flow, so the embedding is shaped by what actually helps
predict the perturbation response.

That is the comparison: same graph, same slot in the conditioning, message passing against a
frozen vector. Because both arrive as a token, switching between them — or masking either out —
leaves the rest of the model untouched.

Message passing is a weighted mean over neighbours with a symmetric normalisation, which is
GraphSAGE-mean with edge weights rather than anything exotic. Two reasons to keep it plain: the
graph is the hypothesis here, not the convolution, and with seven cell contexts a heavier model
is mostly more room to overfit.
"""

from __future__ import annotations

import torch
from torch import nn

from geneflow.conditioning.graph import GeneGraph


def symmetric_norm(graph: GeneGraph) -> torch.Tensor:
    """Edge weights normalised as ``w_ij / sqrt(d_i d_j)``.

    Without it, hub genes — and STRING has very large hubs — dominate every neighbourhood they
    touch, and the embedding of a target gene becomes mostly a readout of how well studied its
    neighbours are.
    """
    degree = graph.degree().clamp(min=1e-12)
    inv_sqrt = degree.pow(-0.5)
    source, destination = graph.edge_index[0], graph.edge_index[1]
    return graph.edge_weight * inv_sqrt[source] * inv_sqrt[destination]


class GraphConv(nn.Module):
    """One message-passing layer: aggregate neighbours, mix with the node's own state.

    Args:
        in_dim: Input width.
        out_dim: Output width.
        dropout: Dropout on the aggregated message.
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_proj = nn.Linear(in_dim, out_dim)
        self.neighbour_proj = nn.Linear(in_dim, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            features: Node features, shape ``(n_genes, in_dim)``.
            edge_index: Shape ``(2, n_edges)``.
            edge_weight: Shape ``(n_edges,)``, already normalised.

        Returns:
            Shape ``(n_genes, out_dim)``.
        """
        source, destination = edge_index[0], edge_index[1]
        messages = features[source] * edge_weight.unsqueeze(-1)
        aggregated = torch.zeros_like(features)
        aggregated.index_add_(0, destination, messages)
        out = self.self_proj(features) + self.neighbour_proj(self.dropout(aggregated))
        return self.norm(out)


class GeneGraphEncoder(nn.Module):
    """Learned gene embeddings refined by message passing over STRING or CollecTRI.

    Node features start as a learned embedding table — the graph carries the structure, and
    there is no sensible per-gene feature vector that is not itself one of the knowledge layers
    we are trying to compare against.

    The whole graph is convolved in one pass and the rows for the batch's target genes are
    gathered from the result, since the graph is small (tens of thousands of nodes) next to the
    cell batch.

    Args:
        graph: The gene-gene graph. Made undirected with self-loops at construction.
        embedding_dim: Width of the initial node embedding table.
        hidden_dim: Width of the hidden message-passing layers.
        out_dim: Width of the conditioning token this produces.
        n_layers: Number of message-passing hops. Two is the usual choice and is already a wide
            neighbourhood on STRING; more tends to oversmooth.
        dropout: Dropout inside the convolutions.
        symmetrise: Materialise both directions of every edge. True for STRING, which is an
            undirected association network. For CollecTRI, False keeps regulation pointing from
            the transcription factor to its targets, which is the direction a knockdown acts in.
    """

    def __init__(
        self,
        graph: GeneGraph,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        out_dim: int = 128,
        n_layers: int = 2,
        dropout: float = 0.1,
        symmetrise: bool = True,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError(f"n_layers must be at least 1, got {n_layers}")
        prepared = (graph.to_undirected() if symmetrise else graph).add_self_loops()
        self.gene_names = list(prepared.gene_names)
        self.out_dim = out_dim

        self.register_buffer("edge_index", prepared.edge_index, persistent=False)
        self.register_buffer("edge_weight", symmetric_norm(prepared), persistent=False)

        self.node_embedding = nn.Embedding(prepared.n_genes, embedding_dim)
        nn.init.normal_(self.node_embedding.weight, std=0.02)

        widths = [embedding_dim] + [hidden_dim] * (n_layers - 1) + [out_dim]
        self.convs = nn.ModuleList(
            [GraphConv(widths[i], widths[i + 1], dropout=dropout) for i in range(n_layers)]
        )
        self.activation = nn.SiLU()
        self._index = {gene: i for i, gene in enumerate(self.gene_names)}

    def forward(self) -> torch.Tensor:
        """Embed every gene in the graph, starting from the learned node table.

        Returns:
            Shape ``(n_genes, out_dim)``.
        """
        return self.forward_from(self.node_embedding.weight)

    def forward_from(self, features: torch.Tensor) -> torch.Tensor:
        """Message passing from node features supplied by the caller.

        The learned table is one choice of starting point and :meth:`forward` uses it. The other
        is to seed each node with its frozen knowledge vector, which makes the GNN strictly "the
        embedding plus propagation over the graph" — the comparison in
        :mod:`geneflow.baselines.graph`. Separating the two means the convolutions are the same
        code in both, so a difference between them is the starting point.

        Args:
            features: Shape ``(n_genes, embedding_dim)``, rows in the graph's node order.

        Returns:
            Shape ``(n_genes, out_dim)``.
        """
        expected = (self.node_embedding.num_embeddings, self.node_embedding.embedding_dim)
        if tuple(features.shape) != expected:
            raise ValueError(
                f"node features are {tuple(features.shape)}, expected {expected} — one row per "
                "graph node in the graph's own order. A mismatched row count would silently "
                "embed the wrong genes."
            )
        for i, conv in enumerate(self.convs):
            features = conv(features, self.edge_index, self.edge_weight)
            if i < len(self.convs) - 1:
                features = self.activation(features)
        return features

    def embed_genes(self, genes: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed a batch of target genes.

        Args:
            genes: Gene symbols, one per row.

        Returns:
            ``(embeddings, coverage)`` of shapes ``(batch, out_dim)`` and ``(batch,)``. A gene
            absent from the graph gets a zero row and False coverage, so the tokenizer masks it
            rather than the model learning from whichever row index it happened to land on.
        """
        all_embeddings = self()
        rows = torch.tensor(
            [self._index.get(gene, -1) for gene in genes],
            dtype=torch.long,
            device=all_embeddings.device,
        )
        covered = rows >= 0
        gathered = all_embeddings[rows.clamp(min=0)]
        return gathered * covered.unsqueeze(-1), covered

    def coverage(self, genes: list[str]) -> torch.Tensor:
        """Which of these genes the graph actually has a node for."""
        return torch.tensor([gene in self._index for gene in genes], dtype=torch.bool)
