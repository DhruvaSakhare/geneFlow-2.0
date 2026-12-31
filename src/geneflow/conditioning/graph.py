"""The gene-gene graph behind the GNN conditioning source.

Two networks are in scope, and they say different things:

- **STRING** — undirected functional association between proteins, edges weighted by a combined
  confidence score. This is the same network the precomputed node2vec embedding comes from,
  which is the point: the GNN and the fixed embedding read the same graph, so the comparison
  between them is about message passing versus a frozen vector, not about the data.
- **CollecTRI** — directed, signed transcription-factor to target regulation. Already used on
  the cell-line side for TF activity; on the gene side it says what the knocked-down gene
  regulates, which is closer to what a CRISPRi knockdown actually does.

The graph itself is an external asset and is not in this repository. Loading is deliberately
left unimplemented rather than faked, because a silently wrong adjacency would produce
plausible-looking numbers.
"""

from __future__ import annotations

import gzip
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING

import numpy as np
import torch

from geneflow.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterator

    from geneflow.conditioning.symbols import SymbolResolver

logger = get_logger("graph")


@contextmanager
def _open_maybe_gzip(path: str | Path) -> Iterator[IO[str]]:
    """Open a text file that may or may not be gzipped, by its suffix."""
    path = Path(path)
    handle = (
        gzip.open(path, "rt", encoding="utf-8")
        if path.suffix == ".gz"
        else path.open("r", encoding="utf-8")
    )
    try:
        yield handle
    finally:
        handle.close()


@dataclass
class GeneGraph:
    """A gene-gene graph in edge-list form.

    Attributes:
        gene_names: Node order; row ``i`` of any embedding is ``gene_names[i]``.
        edge_index: Shape ``(2, n_edges)``, source row then destination row.
        edge_weight: Shape ``(n_edges,)``. STRING combined scores rescaled to ``(0, 1]``, or
            signed CollecTRI weights.
        directed: Whether edges are one-way. STRING is not, CollecTRI is.
        symmetrised: Whether both directions are already present in ``edge_index``. An edge list
            normally names each association once, even an undirected one, so this starts False
            and :meth:`to_undirected` is what materialises the reverses. Without that step
            messages only ever flow the way the file happened to list the pair.
    """

    gene_names: list[str]
    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    directed: bool = False
    symmetrised: bool = False

    def __post_init__(self) -> None:
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError(f"edge_index must be (2, n_edges), got {tuple(self.edge_index.shape)}")
        if self.edge_weight.shape != (self.edge_index.shape[1],):
            raise ValueError(
                f"edge_weight {tuple(self.edge_weight.shape)} does not match "
                f"{self.edge_index.shape[1]} edges"
            )
        if self.n_edges and int(self.edge_index.max()) >= self.n_genes:
            raise ValueError("edge_index refers to a node beyond gene_names")

    @property
    def n_genes(self) -> int:
        return len(self.gene_names)

    @property
    def n_edges(self) -> int:
        return int(self.edge_index.shape[1])

    def index_of(self, genes: list[str]) -> torch.Tensor:
        """Row indices for gene symbols, ``-1`` where the graph has no such node.

        Coverage matters here: STRING misses a slice of target genes, and a gene that is absent
        must become a masked token rather than row zero's embedding.
        """
        lookup = {gene: i for i, gene in enumerate(self.gene_names)}
        return torch.tensor([lookup.get(gene, -1) for gene in genes], dtype=torch.long)

    def to_undirected(self) -> GeneGraph:
        """Materialise the reverse of every edge, so messages flow both ways.

        Idempotent: a graph that already holds both directions is returned unchanged.
        """
        if self.symmetrised:
            return self
        return GeneGraph(
            gene_names=list(self.gene_names),
            edge_index=torch.cat([self.edge_index, self.edge_index.flip(0)], dim=1),
            edge_weight=torch.cat([self.edge_weight, self.edge_weight]),
            directed=False,
            symmetrised=True,
        )

    def add_self_loops(self, weight: float = 1.0) -> GeneGraph:
        """Add a self-loop per node, so a gene keeps its own state through message passing."""
        loops = torch.arange(self.n_genes).repeat(2, 1)
        return GeneGraph(
            gene_names=list(self.gene_names),
            edge_index=torch.cat([self.edge_index, loops], dim=1),
            edge_weight=torch.cat([self.edge_weight, torch.full((self.n_genes,), weight)]),
            directed=self.directed,
            symmetrised=self.symmetrised,
        )

    def degree(self) -> torch.Tensor:
        """Weighted in-degree per node, shape ``(n_genes,)``."""
        degree = torch.zeros(self.n_genes, dtype=self.edge_weight.dtype)
        degree.index_add_(0, self.edge_index[1], self.edge_weight.abs())
        return degree

    def restrict_to(self, genes: set[str] | frozenset[str]) -> GeneGraph:
        """Drop every node outside ``genes``, and every edge touching one.

        This is the per-line pruning: a gene the cell type does not transcribe cannot be party to
        a real functional relationship there, so an edge to it carries no information about what a
        knockdown does in that line -- it only dilutes the neighbourhood that message passing
        averages over.

        Degree normalisation is NOT carried over. :func:`~geneflow.models.gnn.symmetric_norm` and
        :meth:`degree` both recompute from the edge list, so a node's degree here is its degree
        among expressed neighbours. That matters: keeping the full-graph degrees would divide an
        expressed neighbourhood by a count that includes neighbours no longer present, shrinking
        every message by how many unexpressed partners a gene happens to have.

        Nodes are reindexed, so any embedding keyed by row must be re-gathered by gene name.
        """
        keep = [i for i, gene in enumerate(self.gene_names) if gene in genes]
        if not keep:
            raise ValueError(
                "restricting to these genes leaves no nodes at all; the gene set and the graph "
                "probably disagree about symbols"
            )
        remap = torch.full((self.n_genes,), -1, dtype=torch.long)
        remap[torch.tensor(keep, dtype=torch.long)] = torch.arange(len(keep))
        source, destination = self.edge_index[0], self.edge_index[1]
        alive = (remap[source] >= 0) & (remap[destination] >= 0)
        return GeneGraph(
            gene_names=[self.gene_names[i] for i in keep],
            edge_index=torch.stack([remap[source[alive]], remap[destination[alive]]]),
            edge_weight=self.edge_weight[alive],
            directed=self.directed,
            symmetrised=self.symmetrised,
        )

    @classmethod
    def from_arrays(
        cls,
        gene_names: list[str],
        edges: np.ndarray,
        weights: np.ndarray,
        directed: bool = False,
        symmetrised: bool = False,
    ) -> GeneGraph:
        """Build from numpy arrays, as the loaders below will."""
        return cls(
            gene_names=list(gene_names),
            edge_index=torch.as_tensor(edges, dtype=torch.long).reshape(2, -1),
            edge_weight=torch.as_tensor(weights, dtype=torch.float32).reshape(-1),
            directed=directed,
            symmetrised=symmetrised,
        )


#: STRING's per-channel score columns in ``protein.links.detailed``, in file order.
STRING_CHANNELS = (
    "neighborhood",
    "fusion",
    "cooccurence",
    "coexpression",
    "experimental",
    "database",
    "textmining",
)

#: The channels that do not read the benchmark back to us. See :func:`load_string_graph`.
CLEAN_CHANNELS = ("experimental", "database")

#: STRING's random-expectation prior, used when recombining a subset of channels.
STRING_PRIOR = 0.041


def combine_channels(scores: dict[str, float], prior: float = STRING_PRIOR) -> float:
    """Recombine a subset of STRING channels the way STRING combines all of them.

    STRING does not add or average its channels: it corrects each for the random expectation that
    any two proteins are associated, then takes a noisy-OR, then puts the prior back:

        s' = (s - p) / (1 - p),   s = 1 - prod(1 - s'),   s = s * (1 - p) + p

    Using a channel subset therefore means recomputing this on the subset, not reading the
    combined column and hoping. Taking the maximum channel instead would systematically
    understate a pair supported weakly by both channels, and summing would overstate it.

    Args:
        scores: ``{channel: score}`` on STRING's 0-1 scale. Channels absent or zero are ignored.
        prior: The random expectation. STRING uses 0.041 for its combined score.

    Returns:
        The recombined score on the 0-1 scale.
    """
    product = 1.0
    for value in scores.values():
        if value <= 0:
            continue
        corrected = max(0.0, (value - prior) / (1.0 - prior))
        product *= 1.0 - corrected
    combined = 1.0 - product
    return combined * (1.0 - prior) + prior if combined > 0 else 0.0


def load_string_graph(
    path: str | Path,
    gene_names: list[str] | None = None,
    min_score: int = 700,
    info_path: str | Path | None = None,
    resolver: SymbolResolver | None = None,
    channels: tuple[str, ...] | None = None,
) -> GeneGraph:
    """Load STRING as a :class:`GeneGraph`.

    Args:
        path: STRING protein links file for the organism. With ``channels`` this must be the
            ``protein.links.detailed`` file, which is the only one carrying the per-channel
            columns; the plain links file has the combined score alone.
        gene_names: Restrict to these genes, in this order. None keeps every node.
        min_score: Minimum score, on STRING's 0-1000 scale. 700 is STRING's own "high
            confidence" cut; below it the graph gets dense enough that message passing smears
            everything together. With ``channels`` the threshold applies to the RECOMBINED score
            over those channels, not to the combined column, so a 700 cut over two channels is a
            far stricter cut than a 700 cut over all seven.
        channels: Which evidence channels to keep, from :data:`STRING_CHANNELS`. None uses
            STRING's own combined score.

            **This is not a tuning knob.** The text-mining channel is built from the literature
            and the co-expression channel from public expression compendia, and the Perturb-seq
            atlases this project is benchmarked on are in both. An edge supported by those
            channels can therefore encode the very measurement the model is asked to predict,
            which inflates any score read off it. :data:`CLEAN_CHANNELS` — experimental and
            database — is the subset that cannot, and is what any reported number should use.
    """
    links = Path(path)
    if info_path is None:
        # STRING ships the id-to-name table beside the links, under the same version. The
        # `.detailed.` infix belongs to the LINKS file alone -- there is no
        # protein.info.detailed -- so it has to come out of the guessed name, or the one links
        # file carrying the per-channel columns is the one whose info table cannot be found.
        guess = links.parent / links.name.replace("protein.links.detailed", "protein.info").replace(
            "protein.links.full", "protein.info"
        ).replace("protein.links", "protein.info")
        if not guess.exists():
            raise FileNotFoundError(
                f"no protein.info file beside {links}. STRING's links file names proteins by "
                "Ensembl protein id, so the info table is needed to get symbols at all; pass "
                "info_path explicitly."
            )
        info_path = guess

    # Ensembl protein id -> STRING's preferred name, which is a gene symbol of STRING's vintage.
    name_of: dict[str, str] = {}
    with _open_maybe_gzip(info_path) as handle:
        header = handle.readline()
        if "preferred_name" not in header:
            raise ValueError(
                f"{info_path} does not look like a STRING protein.info file: its header is "
                f"{header.strip()!r}"
            )
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 2:
                name_of[fields[0]] = fields[1]
    if not name_of:
        raise ValueError(f"{info_path} held no protein names")

    # Symbols STRING uses that the caller's gene axis does not have under that name are sent
    # through the resolver, so a STRING-vintage name reaches the current gene it became. Guessing
    # here would be worse than elsewhere: a wrong symbol becomes a wrong edge, which is invisible
    # once the graph is built.
    rename: dict[str, str] = {}
    unresolved: set[str] = set()
    if gene_names is not None:
        available = set(gene_names)
        missing = {n for n in name_of.values() if n not in available}
        if missing and resolver is not None:
            resolution = resolver.resolve(sorted(missing), available)
            rename = dict(resolution.resolved)
            unresolved = set(resolution.absent) | set(resolution.ambiguous)
        else:
            unresolved = missing

    index_of = {gene: i for i, gene in enumerate(gene_names)} if gene_names is not None else {}
    next_index = len(index_of)
    rows: list[int] = []
    cols: list[int] = []
    scores: list[float] = []
    kept_names: list[str] = list(gene_names) if gene_names is not None else []

    def _row(protein: str) -> int | None:
        """Row for a protein id, or None if it is not on the gene axis."""
        nonlocal next_index
        symbol = name_of.get(protein)
        if symbol is None:
            return None
        symbol = rename.get(symbol, symbol)
        row = index_of.get(symbol)
        if row is None:
            if gene_names is not None:
                return None  # restricted to the caller's axis on purpose
            row = index_of[symbol] = next_index
            kept_names.append(symbol)
            next_index += 1
        return row

    if channels is not None:
        unknown = [c for c in channels if c not in STRING_CHANNELS]
        if unknown:
            raise ValueError(
                f"unknown STRING channel(s) {unknown}; expected a subset of {STRING_CHANNELS}"
            )
        if not channels:
            raise ValueError("channels is empty, which would keep no evidence at all")

    with _open_maybe_gzip(links) as handle:
        header = handle.readline()
        if "combined_score" not in header:
            raise ValueError(
                f"{links} does not look like a STRING protein.links file: its header is "
                f"{header.strip()!r}"
            )
        columns = header.split()
        # The combined score is found by NAME, not at column 2. In protein.links it is the third
        # column, but in protein.links.detailed column 2 is the neighborhood channel and the
        # combined score is last. Reading index 2 of a detailed file silently scores every edge by
        # one channel, which looks like a sparse graph rather than like a bug.
        try:
            combined_at = columns.index("combined_score")
        except ValueError:  # pragma: no cover - guarded by the header check above
            raise ValueError(f"{links} has no combined_score column; its columns are {columns}")
        wanted: dict[str, int] = {}
        if channels is not None:
            missing = [c for c in channels if c not in columns]
            if missing:
                raise ValueError(
                    f"{links} has no {missing} column(s), so the channels cannot be separated "
                    f"from it. Its columns are {columns}. Channel filtering needs STRING's "
                    "protein.links.DETAILED file; the plain links file carries only the combined "
                    "score, and falling back to that would silently include text-mining and "
                    "co-expression, which is the leak this argument exists to avoid."
                )
            wanted = {c: columns.index(c) for c in channels}
            logger.info(
                "STRING restricted to %s, recombined by noisy-OR at prior %g; the combined "
                "column is ignored",
                ", ".join(channels),
                STRING_PRIOR,
            )
        for line in handle:
            fields = line.split()
            if len(fields) < 3:
                continue
            if wanted:
                if len(fields) <= max(wanted.values()):
                    continue
                score = int(
                    round(
                        1000
                        * combine_channels(
                            {c: int(fields[i]) / 1000.0 for c, i in wanted.items()}
                        )
                    )
                )
            else:
                if len(fields) <= combined_at:
                    continue
                score = int(fields[combined_at])
            if score < min_score:
                continue
            left = _row(fields[0])
            if left is None:
                continue
            right = _row(fields[1])
            if right is None or right == left:
                continue
            rows.append(left)
            cols.append(right)
            scores.append(score)

    if not rows:
        raise ValueError(
            f"no edges survived min_score={min_score} on the given gene axis. Either the axis and "
            "STRING disagree about symbols, or the threshold is too high."
        )

    logger.info(
        "STRING (%s): %d edges at or above %d over %d genes; %d STRING symbols unresolved, "
        "%d renamed through the resolver",
        "+".join(channels) if channels else "combined",
        len(rows),
        min_score,
        len(kept_names),
        len(unresolved),
        len(rename),
    )

    # STRING's combined score runs to 1000. Rescaling to (0, 1] keeps the confidence ordering as
    # message weights rather than discarding it at the threshold.
    return GeneGraph.from_arrays(
        gene_names=kept_names,
        edges=np.asarray([rows, cols], dtype=np.int64),
        weights=np.asarray(scores, dtype=np.float32) / 1000.0,
        directed=False,
        symmetrised=False,
    )


def load_collectri_graph(path: str | Path, gene_names: list[str] | None = None) -> GeneGraph:
    """Load CollecTRI regulation as a directed, signed :class:`GeneGraph`."""
    raise NotImplementedError(
        "load_collectri_graph: pull CollecTRI (via decoupleR/omnipath), keep TF -> target edges "
        "with their sign as the weight, and build a directed graph."
    )
