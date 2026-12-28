"""Two ways of using the STRING graph itself, against a frozen 64-dim embedding of it.

The incumbent arm on H1 is a bilinear ridge over ``string64.npz`` — node2vec-style vectors read
off STRING v12 at a combined score of 400 and frozen before anything is fitted. It is the only
knowledge layer on H1 that beats the mean-effect floor by more than its own fold spread
(0.2643 +/- 0.0032 against 0.2008 +/- 0.0016). The question these arms answer is whether the
graph is worth more than that frozen summary of it.

Two arms, deliberately at opposite ends of the capacity range, because H1 has 240 training
perturbations and a network with real capacity will simply memorise them:

:class:`GraphNeighbourPredictor` has **no trained parameters at all**. A held-out gene's effect is
the confidence-weighted mean of the measured effects of its STRING neighbours that are in the
training set, shrunk toward the training-mean effect by how much neighbour evidence there is. It
is the graph used as a lookup table — the honest floor for any graph method, and the thing a GNN
has to beat before message passing has earned anything.

:class:`GraphNetPredictor` is the GNN: :class:`~geneflow.models.gnn.GeneGraphEncoder` over the
same graph, feeding the same bilinear head the incumbent uses. Holding the head fixed is the
point. The incumbent is ``bias + B W p_g`` with ``p_g`` the frozen vector and ``W`` solved in
closed form; this is ``bias + B W z_g`` with ``z_g`` produced by message passing and ``W`` learned
beside it. Same basis ``B``, same rank, same target, same genes — so a difference between them is
about where the gene vector came from, not about the predictor wrapped around it.

Node features are a config choice and the two settings ask different questions:

- ``node_features="embedding"`` seeds every node with its frozen ``string64`` vector, so the GNN
  starts exactly where the incumbent is and can only add propagation over the graph. This is the
  direct "does the graph add to the embedding" test and is far better behaved on 192 training
  rows, because the held-out gene's own input vector is a known quantity rather than a parameter.
- ``node_features="learned"`` gives every node a free embedding row, so the graph is the ONLY
  thing carrying information between genes. A held-out gene's row then gets gradient solely
  through being a neighbour of training genes, which is the mechanism the graph claims — and
  nothing else. It is the stronger claim and the easier one to overfit.

**Capacity, stated rather than assumed.** With ~192 training rows against 4,000 output genes the
head is bottlenecked to the rank-10 PCA basis of the training effects (640-ish parameters, the
same as the incumbent) and the GNN output width defaults to 64. Training stops on an inner
validation split of the fold's TRAINING perturbations — never the held-out genes — and the epoch
it stopped at and the parameter count are both reported, so the overfitting question is answered
with numbers instead of a reassurance.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from geneflow.conditioning.graph import GeneGraph
from geneflow.models.predictor import (
    PerturbationPredictor,
    PopulationData,
    PredictionRequest,
    pooled_effect,
    resample,
)
from geneflow.utils.logging import get_logger

logger = get_logger("baselines.graph")

#: How a GNN node starts out. See the module docstring — they ask different questions.
NODE_FEATURES = ("embedding", "learned")


def _training_matrix(
    data: PopulationData, genes: Sequence[str] | None = None
) -> tuple[list[str], np.ndarray]:
    """``(genes, effects)`` with effects shaped ``(n_features, n_perturbations)``.

    Built exactly as :class:`~geneflow.baselines.bilinear.BilinearPredictor` builds it — pooled
    across lines, sorted by gene — so the two arms are fitted on identical numbers in identical
    order and any difference between them is the model.
    """
    by_gene = data.effects_by_gene()
    kept = sorted(by_gene if genes is None else (g for g in by_gene if g in set(genes)))
    columns: list[np.ndarray] = []
    names: list[str] = []
    for gene in kept:
        pooled = pooled_effect(by_gene, gene)
        if pooled is None:  # pragma: no cover - effects_by_gene does not yield empties
            continue
        columns.append(np.asarray(pooled, dtype=np.float64))
        names.append(gene)
    if not columns:
        raise ValueError("no training perturbation has a measurable effect")
    return names, np.stack(columns, axis=1)


class GraphNeighbourPredictor(PerturbationPredictor):
    """The graph as a lookup: a gene's effect is its measured neighbours', weighted by confidence.

    No parameters are trained. For a target gene ``g`` with training neighbours ``n`` and edge
    confidences ``w_gn``:

        effect(g) = bias + (sum_n w_gn (effect_n - bias)) / (sum_n w_gn + tau)

    ``tau`` shrinks toward the training-mean effect when a gene has little neighbour evidence, and
    is the only knob. Written as a denominator rather than a separate blend so that a gene with
    one weak neighbour is pulled most of the way back to the bias while a gene with twenty strong
    ones is barely pulled at all — the amount of evidence, not just its direction, decides.

    A gene with no training neighbours at all falls back to the bias, and how many did so is
    reported by :attr:`n_uncovered` rather than left to be inferred from the score.

    Args:
        graph: The gene-gene graph. Symmetrised at construction, since an association listed one
            way round is still an association.
        tau: Shrinkage denominator, in the same units as summed edge confidence.
        hops: 1 uses direct neighbours. 2 also uses neighbours of neighbours, at the product of
            the two confidences, which is the cheap stand-in for message passing and is worth
            having beside the GNN: if two hops closed on the GNN, depth rather than learning was
            what the network was contributing.
        seed: For cell resampling only; the prediction is deterministic.
    """

    name = "graph_neighbour"

    def __init__(
        self,
        graph: GeneGraph,
        tau: float = 1.0,
        hops: int = 1,
        seed: int = 0,
    ) -> None:
        if tau < 0:
            raise ValueError(f"tau must not be negative, got {tau}")
        if hops not in (1, 2):
            raise ValueError(f"hops must be 1 or 2, got {hops}")
        self.graph = graph.to_undirected()
        self.tau = float(tau)
        self.hops = int(hops)
        self.seed = seed
        self._bias: np.ndarray | None = None
        self._effects: dict[str, np.ndarray] = {}
        #: Neighbours of each gene as ``{gene: {neighbour: weight}}``, built once at fit.
        self._neighbours: dict[str, dict[str, float]] = {}
        #: Held-out genes that had no training neighbour and fell back to the bias.
        self.n_uncovered = 0

    def _adjacency(self) -> dict[int, dict[int, float]]:
        """Row -> {row: weight}, from the edge list."""
        out: dict[int, dict[int, float]] = {}
        source = self.graph.edge_index[0].tolist()
        destination = self.graph.edge_index[1].tolist()
        weight = self.graph.edge_weight.tolist()
        for s, d, w in zip(source, destination, weight, strict=True):
            if s == d:
                continue
            # max, not sum: a symmetrised list names the same association twice and adding them
            # would double every edge while leaving an unsymmetrised one single.
            row = out.setdefault(s, {})
            row[d] = max(row.get(d, 0.0), float(w))
        return out

    def fit(self, data: PopulationData) -> GraphNeighbourPredictor:
        """Store the training effects and the neighbour lists restricted to them."""
        names, matrix = _training_matrix(data)
        self._bias = matrix.mean(axis=1)
        self._effects = {gene: matrix[:, i] for i, gene in enumerate(names)}

        index = {gene: i for i, gene in enumerate(self.graph.gene_names)}
        adjacency = self._adjacency()
        trained_rows = {index[g]: g for g in names if g in index}
        self._neighbours = {}
        for gene in self.graph.gene_names:
            row = index[gene]
            direct = adjacency.get(row, {})
            found: dict[int, float] = {}
            for other, weight in direct.items():
                if other in trained_rows:
                    found[other] = max(found.get(other, 0.0), weight)
            if self.hops == 2:
                for other, weight in direct.items():
                    for second, second_weight in adjacency.get(other, {}).items():
                        if second == row or second not in trained_rows:
                            continue
                        # Confidences multiply along a path, so two 0.9 hops are worth less than
                        # one. A gene two hops away never outweighs the same gene one hop away.
                        found[second] = max(found.get(second, 0.0), weight * second_weight)
            if found:
                self._neighbours[gene] = {
                    trained_rows[other]: w
                    for other, w in found.items()
                    if trained_rows[other] != gene
                }
        covered = sum(1 for v in self._neighbours.values() if v)
        logger.info(
            "graph_neighbour: %d training effects, %d of %d graph genes have a training "
            "neighbour at %d hop(s), tau=%g",
            len(names),
            covered,
            self.graph.n_genes,
            self.hops,
            self.tau,
        )
        self.n_uncovered = 0
        return self

    def effect_for(self, gene: str) -> np.ndarray | None:
        """Weighted neighbour mean shrunk toward the bias, or the bias with no neighbours."""
        if self._bias is None:
            raise RuntimeError("fit the predictor before asking it for an effect")
        neighbours = self._neighbours.get(gene) or {}
        usable = {n: w for n, w in neighbours.items() if n in self._effects and n != gene}
        if not usable:
            self.n_uncovered += 1
            return self._bias.copy()
        total = sum(usable.values())
        accumulated = np.zeros_like(self._bias)
        for neighbour, weight in usable.items():
            accumulated += weight * (self._effects[neighbour] - self._bias)
        return self._bias + accumulated / (total + self.tau)

    def predict(self, request: PredictionRequest) -> np.ndarray:
        """The context's own control cells shifted by the predicted effect."""
        effect = self.effect_for(request.target_gene)
        if effect is None:  # pragma: no cover - effect_for always returns for this arm
            raise KeyError(f"no prediction for {request.target_gene!r}")
        rng = np.random.default_rng(self.seed)
        controls = resample(request.control, request.size, rng)
        return np.asarray(controls, dtype=np.float32) + effect.astype(np.float32)


class GraphNetPredictor(PerturbationPredictor):
    """A GNN over STRING feeding the same bilinear head the frozen-embedding arm uses.

    The head is ``bias + B @ W @ z_g``: ``bias`` the training-mean effect, ``B`` the rank-``rank``
    PCA basis of the centred training effect matrix — both computed exactly as the bilinear arm
    computes them — and ``z_g`` the GNN's output for the target gene. Only ``W`` and the GNN are
    trained, by Adam on the squared error in the basis coordinates, which is the same objective
    the closed form solves rather than a different one in disguise.

    Args:
        graph: The gene-gene graph. The same one the frozen embedding was read off, or the
            comparison is about two different graphs.
        gene_features: ``{gene: vector}``, used only when ``node_features="embedding"``, where
            each node starts as its frozen vector. A node the file does not cover starts at zero
            and is marked, so it is message passing alone that gives it a value.
        node_features: ``"embedding"`` or ``"learned"``; see the module docstring.
        rank: Columns of the effect basis. 10, as the bilinear arm.
        hidden_dim: Width inside the message passing.
        out_dim: Width of the gene vector the head sees. 64 to match the frozen embedding, so the
            head has the same number of parameters in both arms.
        n_layers: Message-passing hops.
        dropout: Dropout inside the convolutions.
        weight_decay: L2 on everything trained, the GNN's counterpart to the ridge penalty.
        max_epochs: Upper bound; training usually stops earlier.
        patience: Epochs without an improvement on the inner validation split before stopping.
        val_fraction: Share of the TRAINING perturbations held back to stop on. Never the scored
            genes — a model stopped on the held-out set is selected on it.
        lr: Adam learning rate.
        seed: Seeds the parameter initialisation, the inner split and the cell resampling.
    """

    name = "graph_net"

    def __init__(
        self,
        graph: GeneGraph,
        gene_features: Mapping[str, np.ndarray] | None = None,
        node_features: str = "embedding",
        rank: int = 10,
        hidden_dim: int = 64,
        out_dim: int = 64,
        n_layers: int = 2,
        dropout: float = 0.1,
        weight_decay: float = 1e-2,
        max_epochs: int = 400,
        patience: int = 40,
        val_fraction: float = 0.2,
        lr: float = 3e-3,
        seed: int = 0,
    ) -> None:
        if node_features not in NODE_FEATURES:
            raise ValueError(
                f"unknown node_features {node_features!r}; expected one of {NODE_FEATURES}"
            )
        if node_features == "embedding" and not gene_features:
            raise ValueError(
                "node_features='embedding' needs gene_features=; with none every node would "
                "start at zero and the arm would silently become the 'learned' one without a "
                "learned table, which cannot carry anything at all"
            )
        if not 0.0 < val_fraction < 1.0:
            raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
        self.graph = graph
        self.gene_features = {
            str(k): np.asarray(v, dtype=np.float32).reshape(-1)
            for k, v in (gene_features or {}).items()
        }
        self.node_features = node_features
        self.rank = rank
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.n_layers = n_layers
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.lr = lr
        self.seed = seed
        self._bias: np.ndarray | None = None
        self._basis: np.ndarray | None = None
        self._embeddings: dict[str, np.ndarray] = {}
        self._head: np.ndarray | None = None
        #: Filled at fit, and reported: the epoch training stopped at, the parameter count and the
        #: best inner-validation loss. The capacity question is answered from these.
        self.fit_report: dict[str, float] = {}

    # ------------------------------------------------------------------ fit

    def fit(self, data: PopulationData) -> GraphNetPredictor:
        """Train the GNN and head on the training perturbations, stopping on an inner split."""
        import torch
        from torch import nn

        from geneflow.models.gnn import GeneGraphEncoder

        names, matrix = _training_matrix(data)
        present = [g for g in names if g in set(self.graph.gene_names)]
        if len(present) < 4:
            raise ValueError(
                f"only {len(present)} of {len(names)} training perturbations are nodes in the "
                "graph, which is too few to fit and too few to be a coverage problem worth "
                "working around. Check that the graph and the data use the same gene symbols."
            )
        keep = [i for i, g in enumerate(names) if g in set(self.graph.gene_names)]
        matrix = matrix[:, keep]
        names = present

        self._bias = matrix.mean(axis=1)
        centred = matrix - self._bias[:, None]
        rank = min(self.rank, min(centred.shape))
        left, _, _ = np.linalg.svd(centred, full_matrices=False)
        self._basis = left[:, :rank]
        # The target in basis coordinates. Projecting the target once is equivalent to measuring
        # the loss in gene space through an orthonormal basis, and is 4,000 times cheaper.
        coords = self._basis.T @ centred  # (rank, n_perturbations)

        torch.manual_seed(self.seed)
        encoder = GeneGraphEncoder(
            self.graph,
            embedding_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            out_dim=self.out_dim,
            n_layers=self.n_layers,
            dropout=self.dropout,
            symmetrise=not self.graph.directed,
        )
        node_input: torch.Tensor | None = None
        projection: nn.Module | None = None
        if self.node_features == "embedding":
            width = len(next(iter(self.gene_features.values())))
            rows = np.zeros((len(encoder.gene_names), width), dtype=np.float32)
            covered = 0
            for i, gene in enumerate(encoder.gene_names):
                vector = self.gene_features.get(gene)
                if vector is not None:
                    rows[i] = vector
                    covered += 1
            node_input = torch.from_numpy(rows)
            projection = nn.Linear(width, self.hidden_dim)
            logger.info(
                "graph_net: %d of %d nodes seeded from the frozen embedding",
                covered,
                len(encoder.gene_names),
            )

        head = nn.Linear(self.out_dim, rank, bias=False)
        nn.init.zeros_(head.weight)  # start at the bias-only prediction, which is the floor
        modules = [encoder, head] + ([projection] if projection is not None else [])
        parameters = [p for m in modules for p in m.parameters()]
        n_parameters = sum(int(p.numel()) for p in parameters)

        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(names))
        n_val = max(1, int(round(self.val_fraction * len(names))))
        val_rows = set(order[:n_val].tolist())
        train_rows = [i for i in range(len(names)) if i not in val_rows]
        if len(train_rows) < 2:
            raise ValueError(
                f"{len(names)} training perturbations leaves {len(train_rows)} after the inner "
                "validation split; lower val_fraction or do not use this arm on this split"
            )

        index = {gene: i for i, gene in enumerate(encoder.gene_names)}
        gene_rows = torch.tensor([index[g] for g in names], dtype=torch.long)
        target = torch.from_numpy(np.ascontiguousarray(coords.T, dtype=np.float32))
        train_idx = torch.tensor(train_rows, dtype=torch.long)
        val_idx = torch.tensor(sorted(val_rows), dtype=torch.long)

        optimiser = torch.optim.Adam(parameters, lr=self.lr, weight_decay=self.weight_decay)

        def _forward() -> torch.Tensor:
            if projection is not None and node_input is not None:
                features = projection(node_input)
                embeddings = encoder.forward_from(features)
            else:
                embeddings = encoder()
            return head(embeddings[gene_rows])

        best = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = 0
        since = 0
        for epoch in range(1, self.max_epochs + 1):
            for module in modules:
                module.train()
            optimiser.zero_grad(set_to_none=True)
            predicted = _forward()
            loss = torch.nn.functional.mse_loss(predicted[train_idx], target[train_idx])
            loss.backward()
            optimiser.step()

            for module in modules:
                module.eval()
            with torch.no_grad():
                validation = float(
                    torch.nn.functional.mse_loss(_forward()[val_idx], target[val_idx])
                )
            if validation < best - 1e-9:
                best, best_epoch, since = validation, epoch, 0
                best_state = {
                    f"{i}.{k}": v.detach().clone()
                    for i, m in enumerate(modules)
                    for k, v in m.state_dict().items()
                }
            else:
                since += 1
                if since >= self.patience:
                    break

        if best_state is not None:
            for i, module in enumerate(modules):
                module.load_state_dict(
                    {k.split(".", 1)[1]: v for k, v in best_state.items() if k.startswith(f"{i}.")}
                )
        for module in modules:
            module.eval()

        # Every gene's vector is frozen into a dict here, so prediction needs no torch and the
        # scoring path is identical to the frozen-embedding arm's: a dict lookup and a matmul.
        with torch.no_grad():
            if projection is not None and node_input is not None:
                all_embeddings = encoder.forward_from(projection(node_input))
            else:
                all_embeddings = encoder()
            as_numpy = all_embeddings.detach().cpu().numpy().astype(np.float64)
        self._embeddings = {gene: as_numpy[i] for gene, i in index.items()}
        self._head = head.weight.detach().cpu().numpy().astype(np.float64)  # (rank, out_dim)

        self.fit_report = {
            "n_parameters": float(n_parameters),
            "n_train_rows": float(len(train_rows)),
            "n_val_rows": float(len(val_rows)),
            "stopped_epoch": float(epoch),
            "best_epoch": float(best_epoch),
            "best_val_mse": float(best),
            "rank": float(rank),
        }
        logger.info(
            "graph_net: %d parameters, %d train / %d val rows, best epoch %d of %d, val mse %.5f",
            n_parameters,
            len(train_rows),
            len(val_rows),
            best_epoch,
            epoch,
            best,
        )
        return self

    # -------------------------------------------------------------- predict

    def effect_for(self, gene: str) -> np.ndarray | None:
        """``bias + B @ W @ z_gene``, or None if the gene is not a node in the graph."""
        if self._bias is None or self._basis is None:
            raise RuntimeError("fit the predictor before asking it for an effect")
        vector = self._embeddings.get(gene)
        if vector is None or self._head is None:
            return None
        return self._bias + self._basis @ (self._head @ vector)

    def predict(self, request: PredictionRequest) -> np.ndarray:
        """The context's own control cells shifted by the predicted effect."""
        effect = self.effect_for(request.target_gene)
        if effect is None:
            if self._bias is None:  # pragma: no cover - set together with the basis
                raise RuntimeError("fit the predictor before asking it to predict")
            effect = self._bias
        rng = np.random.default_rng(self.seed)
        controls = resample(request.control, request.size, rng)
        return np.asarray(controls, dtype=np.float32) + effect.astype(np.float32)
