"""Target-gene knowledge layers.

Views of the knocked-down gene, led by the interactome. They differ in coverage and in what they
say, so each is its own conditioning token and each reports its own coverage mask.

The interactome appears twice on purpose, as the experiment the design is built around:

* :class:`SPACEEmbedding` — the STRING team's own protein embeddings, frozen;
* :class:`~geneflow.models.gnn.GeneGraphEncoder` — a GNN over the STRING graph, trained with
  the flow matching loss.

Same network, one representation fixed in advance and one learned against the task.
"""

from __future__ import annotations

import gzip
import io
import json
import re
from pathlib import Path
from typing import IO, TYPE_CHECKING

import numpy as np

from geneflow.conditioning.base import ConditioningSource
from geneflow.utils.logging import get_logger

if TYPE_CHECKING:
    from geneflow.conditioning.symbols import SymbolResolver

logger = get_logger(__name__)

#: STRING keys proteins as ``<taxon>.<ensembl protein id>``, e.g. ``9606.ENSP00000269305``.
_STRING_PROTEIN_ID = re.compile(r"^\d+\.ENSP\d+")


class SPACEEmbedding(ConditioningSource):
    """Frozen protein embeddings from the STRING team's SPACE, the interactome baseline.

    These are released vectors that combine the STRING network with sequence, so they bring more
    than our own graph does and they are not fitted to anything of ours. That makes them the
    right control for :class:`~geneflow.models.gnn.GeneGraphEncoder`: the GNN passes messages
    over the STRING graph and is trained with the flow matching loss, SPACE is the same
    interactome frozen into a vector beforehand. Ablating one against the other answers whether
    learning the gene representation against the perturbation response buys anything over a good
    pretrained one.

    The vectors are an external asset. Loading raises until they are on disk rather than
    returning anything invented, and ``dim`` has to match the released width.

    A gene the released vectors do not carry stays in the layer as a zero row that
    :meth:`covers` reports as missing, which the assembler turns into a *masked* token. That is
    deliberate: STRING's coverage of a perturbation panel is partial, and a dropped layer would
    make an ablation arm that claims to test STRING while running without it.

    Args:
        embeddings: Path to the downloaded SPACE embeddings. ``.npz``, ``.npy`` sidecar-free
            ``.pt``, and whitespace- or comma-separated text (optionally ``.gz``) are read; the
            text form is one row per protein, the id first and the vector after it.
        dim: Embedding width, as released. Checked against the file.
        aliases: Optional STRING ``protein.aliases`` table, used to map STRING protein ids to
            gene symbols. Required only when the embedding file is keyed by protein id.
        gene_names: The project's gene space. When given, only these symbols are kept, so the
            layer's keys are exactly the symbols the rest of the pipeline uses.
    """

    key_kind = "target_gene"
    name = "space"

    def __init__(
        self,
        embeddings: str | Path | None = None,
        dim: int = 128,
        aliases: str | Path | None = None,
        gene_names: list[str] | None = None,
    ) -> None:
        self.path = Path(embeddings) if embeddings else None
        self.dim = dim
        self.aliases = Path(aliases) if aliases else None
        self.gene_names = list(gene_names) if gene_names else None
        self._embeddings: dict[str, np.ndarray] = {}
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        """Whether :meth:`load` has run. An unloaded layer covers nothing."""
        return self._loaded

    def load(self) -> SPACEEmbedding:
        """Read the released vectors and key them by gene symbol.

        Raises:
            ValueError: If no path was configured, or the file's width disagrees with
                :attr:`dim`, or the file is keyed by STRING protein ids and no alias table was
                given to map them onto symbols.
            FileNotFoundError: If the configured path is not on this machine. The assets live on
                the cluster; failing by name beats training a "with STRING" arm on zeros.
        """
        if self.path is None:
            raise ValueError(
                "SPACEEmbedding has no embeddings path: set conditioning.sources.space."
                "embeddings to the released SPACE vectors (on the cluster under "
                "/work3/.../string/) before loading this layer"
            )
        if not self.path.exists():
            raise FileNotFoundError(
                f"SPACE embeddings not found at {self.path}. The STRING assets are on the "
                "cluster; copy them locally or point conditioning.sources.space.embeddings at "
                "them. The layer is not silently skipped, because an ablation arm named 'space' "
                "must either have STRING or say that it does not."
            )

        raw = self._read(self.path)
        if not raw:
            raise ValueError(f"SPACE embeddings at {self.path} contain no rows")

        width = len(next(iter(raw.values())))
        if width != self.dim:
            raise ValueError(
                f"SPACE embeddings at {self.path} are {width}-wide but dim={self.dim}; set "
                "conditioning.sources.space.dim to the released width (the velocity field's "
                "per-layer projection is built from it)"
            )

        aliases = self._read_aliases() if self.aliases else {}
        keyed: dict[str, np.ndarray] = {}
        unmapped = 0
        for key, vector in raw.items():
            symbol = aliases.get(key, key)
            if _STRING_PROTEIN_ID.match(symbol):
                unmapped += 1
                continue
            keyed[symbol] = np.asarray(vector, dtype=np.float32)
        if not keyed and unmapped:
            raise ValueError(
                f"SPACE embeddings at {self.path} are keyed by STRING protein ids "
                "(e.g. 9606.ENSP00000269305) and no alias table maps them onto gene symbols; "
                "pass conditioning.sources.space.aliases pointing at STRING's protein.aliases "
                "file for the organism"
            )
        if unmapped:
            logger.warning(
                "%s: %d/%d SPACE rows kept their STRING protein id and were dropped",
                self.name,
                unmapped,
                len(raw),
            )

        if self.gene_names is not None:
            wanted = set(self.gene_names)
            keyed = {gene: vector for gene, vector in keyed.items() if gene in wanted}
            logger.info(
                "%s: %d/%d genes of the project's gene space covered by SPACE",
                self.name,
                len(keyed),
                len(wanted),
            )

        self._embeddings = keyed
        self._loaded = True
        return self

    def as_mapping(self) -> dict[str, np.ndarray]:
        """``{gene symbol: vector}`` for the genes this layer covers.

        The door the baselines read through, so that the nearest-neighbour floor and the
        conditioning layer are using the same vectors keyed the same way — aliases resolved,
        STRING protein ids dropped, the gene space applied. A floor computed off a separately
        parsed copy of the file is not a floor for the thing it is meant to bound.

        Raises:
            RuntimeError: If :meth:`load` has not run. An empty mapping would silently turn the
                feature-similarity baseline back into the effect-similarity one.
        """
        if not self._loaded:
            raise RuntimeError("SPACEEmbedding.as_mapping() before load(); call load() first")
        return dict(self._embeddings)

    @staticmethod
    def _open(path: Path) -> IO[str]:
        if path.suffix == ".gz":
            return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
        return path.open(encoding="utf-8")

    def _read(self, path: Path) -> dict[str, np.ndarray]:
        """Read whichever of the released formats this file is in."""
        suffixes = [s for s in path.suffixes if s != ".gz"]
        suffix = suffixes[-1].lower() if suffixes else ""

        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as handle:
                keys = set(handle.files)
                # ("genes", "emb") is what this project's own derived assets use —
                # derived/string64.npz (18,533 x 64, STRING v12 at min_score 400) and
                # derived/genept_ada.npz (18,533 x 1,536) are both written that way, with a
                # boolean `have` marking the rows that are real rather than padding. Honouring
                # `have` matters: a padded row is a zero vector, and loading it as an embedding
                # would present "no information about this gene" as a confident point in the
                # space, which the coverage mask exists to distinguish.
                for names_key, values_key in (
                    ("genes", "embeddings"),
                    ("genes", "emb"),
                    ("names", "vectors"),
                ):
                    if {names_key, values_key} <= keys:
                        names = [str(name) for name in handle[names_key]]
                        values = np.asarray(handle[values_key], dtype=np.float32)
                        if len(names) != values.shape[0]:
                            raise ValueError(
                                f"{path}: {len(names)} names for {values.shape[0]} vectors"
                            )
                        if "have" in keys:
                            have = np.asarray(handle["have"], dtype=bool)
                            if len(have) != len(names):
                                raise ValueError(
                                    f"{path}: {len(have)} coverage flags for {len(names)} genes"
                                )
                            dropped = int((~have).sum())
                            if dropped:
                                logger.info(
                                    "%s: %d/%d rows marked absent by `have` and skipped",
                                    self.name,
                                    dropped,
                                    len(names),
                                )
                            names = [n for n, keep in zip(names, have, strict=True) if keep]
                            values = values[have]
                        return dict(zip(names, values, strict=True))
                # Otherwise one array per gene, which is what np.savez(**{gene: vec}) writes.
                return {name: np.asarray(handle[name], dtype=np.float32) for name in handle.files}

        if suffix == ".pt":
            import torch

            # weights_only: the asset is data, so it never needs to unpickle arbitrary objects.
            blob = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(blob, dict) and {"genes", "embeddings"} <= set(blob):
                names = [str(name) for name in blob["genes"]]
                values = np.asarray(blob["embeddings"], dtype=np.float32)
                return dict(zip(names, values, strict=True))
            if isinstance(blob, dict):
                return {
                    str(gene): np.asarray(vector, dtype=np.float32)
                    for gene, vector in blob.items()
                }
            raise ValueError(f"{path}: expected a dict of gene -> vector in the .pt file")

        if suffix in {".tsv", ".txt", ".csv", ""}:
            separator = "," if suffix == ".csv" else None
            out: dict[str, np.ndarray] = {}
            with self._open(path) as handle:
                for line in handle:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    fields = line.split(separator) if separator else line.split()
                    if len(fields) < 2:
                        continue
                    try:
                        vector = np.asarray(fields[1:], dtype=np.float32)
                    except ValueError:
                        continue  # a header row
                    out[fields[0]] = vector
            return out

        raise ValueError(
            f"{path}: unsupported SPACE embedding format {suffix!r}; expected .npz, .pt or a "
            "text table"
        )

    def _read_aliases(self) -> dict[str, str]:
        """STRING protein id -> gene symbol, from STRING's own alias table.

        The table lists several aliases per protein from different sources; the first one wins,
        which for STRING's file ordering is the primary symbol.
        """
        if self.aliases is None:
            return {}
        if not self.aliases.exists():
            raise FileNotFoundError(
                f"STRING alias table not found at {self.aliases}; it maps protein ids onto the "
                "gene symbols the rest of the pipeline uses"
            )
        mapping: dict[str, str] = {}
        with self._open(self.aliases) as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                fields = line.split("\t")
                if len(fields) < 2:
                    continue
                mapping.setdefault(fields[0], fields[1])
        return mapping

    def embed(self, keys: list[str]) -> np.ndarray:
        out = np.zeros((len(keys), self.dim), dtype=np.float32)
        for row, key in enumerate(keys):
            if key in self._embeddings:
                out[row] = self._embeddings[key]
        return out

    def covers(self, keys: list[str]) -> np.ndarray:
        return np.array([key in self._embeddings for key in keys], dtype=bool)


class GOTerms(ConditioningSource):
    """Gene Ontology annotations as a (reduced) multi-hot vector.

    Args:
        obo: Path to ``go-basic.obo``.
        annotations: Path to the human GAF annotation file.
        namespaces: Which ontologies to use.
        max_fraction: Drop terms annotating more than this fraction of genes. Note this is a
            *fraction*, so on a small gene set every term exceeds it and nothing survives; that is
            correct on the real ontology, where the root terms annotate nearly everything, but it
            means small fixtures must raise it.
        min_genes: Drop terms annotating fewer genes than this, which removes the long tail of
            terms that would otherwise each identify a single gene.
        dim: Width after dimensionality reduction; ``None`` keeps the raw multi-hot vector.
    """

    key_kind = "target_gene"
    name = "go"

    def __init__(
        self,
        obo: str | Path | None = None,
        annotations: str | Path | None = None,
        namespaces: tuple[str, ...] = ("biological_process", "molecular_function"),
        min_genes: int = 10,
        max_fraction: float = 0.5,
        dim: int | None = 64,
    ) -> None:
        self.obo = Path(obo) if obo else None
        self.annotations = Path(annotations) if annotations else None
        self.namespaces = namespaces
        self.min_genes = min_genes
        self.max_fraction = max_fraction
        self.dim = dim or 0
        self._vectors: dict[str, np.ndarray] = {}

    #: GAF columns actually read, by index. The file has 17 tab-separated columns and no header.
    _GAF_SYMBOL = 2
    _GAF_QUALIFIER = 3
    _GAF_TERM = 4
    _GAF_EVIDENCE = 6
    _GAF_ASPECT = 8

    #: GAF aspect letters to ontology names, so `namespaces` can be given in readable form.
    _ASPECTS = {"P": "biological_process", "F": "molecular_function", "C": "cellular_component"}

    def fit(self) -> GOTerms:
        """Parse the ontology, propagate annotations up the DAG, filter and reduce.

        Propagation is the part that matters and the part that is easy to skip. GO is a DAG with
        the *true path rule*: a gene annotated to "mitochondrial translation" is thereby annotated
        to "translation" and to "cellular process". Without propagating, two genes in the same
        process share no term unless a curator happened to annotate them at the same depth, and the
        layer measures annotation style rather than biology.

        Raises:
            FileNotFoundError: If either file is missing. They are downloadable but large, and a
                silently empty layer would score as "GO does not help".
            ValueError: If no term survives filtering.
        """
        if self.obo is None or self.annotations is None:
            raise ValueError(
                "GOTerms needs both obo= and annotations=; set conditioning.sources.go. Without "
                "them this layer would embed nothing and the ablation would read that as GO "
                "carrying no signal."
            )
        for path in (self.obo, self.annotations):
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} is not on this machine. go-basic.obo and goa_human.gaf.gz come from "
                    "current.geneontology.org; they are not in the repository because they are "
                    "tens of megabytes and versioned by date."
                )

        parents, namespace_of = self._read_obo(self.obo)
        direct = self._read_gaf(self.annotations)

        # Propagate each gene's terms to every ancestor. Memoised per term, because the ontology
        # has ~40k terms and many genes share leaves; without it this is the slow step.
        ancestry: dict[str, set[str]] = {}

        def ancestors(term: str) -> set[str]:
            if term in ancestry:
                return ancestry[term]
            ancestry[term] = set()  # guards against a cycle in a malformed ontology
            out = {term}
            for parent in parents.get(term, ()):  # noqa: SIM118
                out |= ancestors(parent)
            ancestry[term] = out
            return out

        wanted = set(self.namespaces)
        per_gene: dict[str, set[str]] = {}
        for gene, terms in direct.items():
            closure: set[str] = set()
            for term in terms:
                closure |= ancestors(term)
            closure = {t for t in closure if namespace_of.get(t) in wanted}
            if closure:
                per_gene[gene] = closure

        counts: dict[str, int] = {}
        for terms in per_gene.values():
            for term in terms:
                counts[term] = counts.get(term, 0) + 1

        # Both ends are dropped. Rare terms each identify a handful of genes, so they act as gene
        # identifiers rather than descriptions; universal terms ("biological_process" itself,
        # annotating nearly everything) carry no information and dominate the leading components.
        ceiling = self.max_fraction * len(per_gene)
        kept = sorted(t for t, n in counts.items() if self.min_genes <= n <= ceiling)
        if not kept:
            raise ValueError(
                f"no GO term annotates between {self.min_genes} and {int(ceiling)} genes; "
                "min_genes is too high or the namespaces exclude everything"
            )
        logger.info(
            "go: %d genes, %d terms after propagation, %d kept (annotating %d-%d genes)",
            len(per_gene),
            len(counts),
            len(kept),
            self.min_genes,
            int(ceiling),
        )

        index = {term: i for i, term in enumerate(kept)}
        genes = sorted(per_gene)
        multi_hot = np.zeros((len(genes), len(kept)), dtype=np.float32)
        for row, gene in enumerate(genes):
            for term in per_gene[gene]:
                position = index.get(term)
                if position is not None:
                    multi_hot[row, position] = 1.0

        if self.dim and self.dim < multi_hot.shape[1]:
            from sklearn.decomposition import TruncatedSVD

            # TruncatedSVD rather than PCA: the matrix is sparse and binary, and centring it would
            # destroy that sparsity for no gain in what the components mean.
            reducer = TruncatedSVD(n_components=self.dim, random_state=0)
            vectors = reducer.fit_transform(multi_hot).astype(np.float32)
            logger.info(
                "go: reduced %d terms to %d components, keeping %.1f%% of the variance",
                multi_hot.shape[1],
                self.dim,
                100 * float(reducer.explained_variance_ratio_.sum()),
            )
        else:
            vectors = multi_hot

        self._vectors = {gene: vectors[row] for row, gene in enumerate(genes)}
        self._loaded = True
        return self

    def _read_obo(self, path: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
        """``{term: [parent, ...]}`` and ``{term: namespace}`` from go-basic.obo.

        Reads ``is_a`` and ``part_of``, which are the two relations the true path rule applies to
        in the basic ontology, and skips obsolete terms: a gene annotated to an obsolete term
        should not inherit a branch that no longer exists.
        """
        parents: dict[str, list[str]] = {}
        namespace_of: dict[str, str] = {}
        term = None
        obsolete = False
        with path.open() as handle:
            for raw in handle:
                line = raw.strip()
                if line == "[Term]":
                    term, obsolete = None, False
                    continue
                if line.startswith("[") and line != "[Term]":
                    term = None  # a [Typedef] stanza, not a term
                    continue
                if term is None and line.startswith("id: GO:"):
                    term = line[4:].strip()
                    parents.setdefault(term, [])
                    continue
                if term is None:
                    continue
                if line == "is_obsolete: true":
                    obsolete = True
                    parents.pop(term, None)
                    namespace_of.pop(term, None)
                    continue
                if obsolete:
                    continue
                if line.startswith("namespace: "):
                    namespace_of[term] = line[len("namespace: ") :].strip()
                elif line.startswith("is_a: GO:"):
                    parents[term].append(line[len("is_a: ") :].split("!")[0].strip())
                elif line.startswith("relationship: part_of GO:"):
                    rest = line[len("relationship: part_of ") :]
                    parents[term].append(rest.split("!")[0].strip())
        return parents, namespace_of

    def _read_gaf(self, path: Path) -> dict[str, set[str]]:
        """``{gene_symbol: {term, ...}}`` from a GAF file, gzipped or not.

        NOT-qualified annotations are skipped: those record that a gene is specifically *not* in a
        process, so counting them as membership inverts exactly the curation that was most
        careful.
        """
        direct: dict[str, set[str]] = {}
        skipped_not = 0
        # The same opener the STRING loader uses, rather than a second copy of the same
        # two-line guess about whether a file is gzipped.
        from geneflow.conditioning.graph import _open_maybe_gzip

        with _open_maybe_gzip(path) as handle:
            for raw in handle:
                if raw.startswith("!"):
                    continue
                fields = raw.rstrip("\n").split("\t")
                if len(fields) <= self._GAF_ASPECT:
                    continue
                if "NOT" in fields[self._GAF_QUALIFIER].split("|"):
                    skipped_not += 1
                    continue
                if self._ASPECTS.get(fields[self._GAF_ASPECT]) not in self.namespaces:
                    continue
                symbol = fields[self._GAF_SYMBOL].strip()
                term = fields[self._GAF_TERM].strip()
                if symbol and term.startswith("GO:"):
                    direct.setdefault(symbol, set()).add(term)
        logger.info(
            "go: %d genes directly annotated, %d NOT-qualified annotations skipped",
            len(direct),
            skipped_not,
        )
        return direct

    def embed(self, keys: list[str]) -> np.ndarray:
        """Vectors for ``keys``, zero where a gene has no annotation in these namespaces."""
        if not self._vectors:
            raise RuntimeError("GOTerms was not fitted; call fit() first")
        width = len(next(iter(self._vectors.values())))
        zero = np.zeros(width, dtype=np.float32)
        return np.stack([self._vectors.get(key, zero) for key in keys])

    def covers(self, keys: list[str]) -> np.ndarray:
        return np.array([key in self._vectors for key in keys], dtype=bool)


class DepMapCoDependency(ConditioningSource):
    """Co-dependency profile from DepMap CRISPR screens.

    Two genes whose knockouts affect viability across cell lines in the same pattern tend to act in
    the same process — a signal that is orthogonal to both sequence and the curated interactome,
    and that is itself measured across cellular contexts.

    **What the embedding is.** Each gene has a vector of viability effects across cell lines. Two
    genes in the same process have *correlated* profiles, so the profiles are standardised per gene
    before reduction: co-dependency is about the pattern across lines, not about how essential a
    gene is on average. That does deliberately discard mean essentiality, which is real signal --
    but it is one scalar, it is the direction PC1 would otherwise be spent on, and a model that
    wants it can have it as its own feature rather than having it dominate sixty-four.

    **On the zero fill.** The DepMap release stores an unscreened gene-line pair as missing, and
    the extraction here filled those with 0.0 -- which in gene-effect units means "knocking this out
    did not change viability". Fill and signal are therefore indistinguishable. Measured on this
    file it is 3.1% of entries with no all-zero gene, so it is a minor contamination rather than a
    structural one, but it sets a floor on how much a weak correlation can be trusted.

    Args:
        gene_effect: Either a directory in the Arc ``pie`` layout (``embeddings.npy`` plus
            ``meta.json``, genes as ``keys``, lines as columns) or a DepMap
            ``CRISPRGeneEffect.csv``. The directory form is what the cluster has.
        dim: Width of the reduced co-dependency embedding.
        resolver: Optional symbol resolver, so a gene named by an older symbol still finds its
            profile. Without one, coverage is whatever the two files happen to agree on.
    """

    key_kind = "target_gene"
    name = "depmap"

    def __init__(
        self,
        gene_effect: str | Path | None = None,
        dim: int = 64,
        resolver: SymbolResolver | None = None,
    ) -> None:
        self.gene_effect = Path(gene_effect) if gene_effect else None
        self.dim = dim
        self.resolver = resolver
        self._embeddings: dict[str, np.ndarray] = {}
        self._n_cell_lines = 0

    @property
    def embeddings(self) -> dict[str, np.ndarray]:
        """The fitted ``{gene: vector}`` map, for callers that need to write it out."""
        return self._embeddings

    @property
    def n_cell_lines(self) -> int:
        """How many cell lines the profiles spanned, kept as provenance for the written file."""
        return self._n_cell_lines

    def _read_profiles(self) -> tuple[list[str], np.ndarray]:
        """Gene symbols and their line-by-line effect profiles, from either layout."""
        if self.gene_effect is None:
            raise ValueError("DepMapCoDependency needs a gene_effect path before fit()")
        path = self.gene_effect
        if path.is_dir():
            meta_path, array_path = path / "meta.json", path / "embeddings.npy"
            for needed in (meta_path, array_path):
                if not needed.exists():
                    raise FileNotFoundError(
                        f"{path} looks like a pie source directory but {needed.name} is missing"
                    )
            meta = json.loads(meta_path.read_text())
            if meta.get("index") != "pert":
                raise ValueError(
                    f"{meta_path} is indexed by {meta.get('index')!r}, not 'pert'; this loader "
                    "expects one row per gene, and transposing silently would correlate cell "
                    "lines with each other instead of genes"
                )
            genes = [str(k) for k in meta["keys"]]
            profiles = np.load(array_path).astype(np.float64)
        else:
            import csv

            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                next(reader)  # the header is cell lines; only the gene column is needed
                genes, rows = [], []
                for record in reader:
                    # DepMap writes "SYMBOL (12345)"; the symbol is what our gene axis uses.
                    genes.append(record[0].split(" (")[0])
                    rows.append([float(v) if v else 0.0 for v in record[1:]])
            profiles = np.asarray(rows, dtype=np.float64)

        if profiles.shape[0] != len(genes):
            raise ValueError(
                f"{profiles.shape[0]} profile rows but {len(genes)} gene names; the array and its "
                "index disagree, so rows cannot be attributed to genes"
            )
        return genes, profiles

    def fit(self) -> DepMapCoDependency:
        """Correlate gene-effect profiles across lines and reduce to ``dim`` components."""
        genes, profiles = self._read_profiles()

        # Standardise each gene's profile across lines, so the reduction sees correlation rather
        # than magnitude. A gene with no variation across lines carries no co-dependency signal at
        # all; it is dropped rather than divided by zero.
        centred = profiles - profiles.mean(axis=1, keepdims=True)
        scale = centred.std(axis=1)
        informative = scale > 0
        if not informative.any():
            raise ValueError("no gene varies across cell lines; the profiles carry no signal")
        centred = centred[informative] / scale[informative, None]
        kept = [gene for gene, keep in zip(genes, informative, strict=True) if keep]

        self._n_cell_lines = int(profiles.shape[1])
        rank = min(self.dim, *centred.shape)
        left, singular, _ = np.linalg.svd(centred, full_matrices=False)
        reduced = left[:, :rank] * singular[:rank]
        self._embeddings = {
            gene: reduced[row].astype(np.float32) for row, gene in enumerate(kept)
        }
        logger.info(
            "DepMap: %d genes over %d cell lines reduced to %d components (%d dropped as "
            "invariant across lines)",
            len(kept),
            profiles.shape[1],
            rank,
            len(genes) - len(kept),
        )
        return self

    def embed(self, keys: list[str]) -> np.ndarray:
        """Embed target genes, zero-filling the ones DepMap never screened.

        A zero row is paired with a False from :meth:`covers`, so the tokenizer masks it instead of
        the model reading "no co-dependency with anything" as a measurement.
        """
        if not self._embeddings:
            raise RuntimeError("call fit() before embed()")
        width = len(next(iter(self._embeddings.values())))
        if self.resolver is not None:
            resolution = self.resolver.resolve(keys, set(self._embeddings))
            lookup = resolution.resolved
        else:
            lookup = {}
        out = np.zeros((len(keys), width), dtype=np.float32)
        for row, key in enumerate(keys):
            vector = self._embeddings.get(lookup.get(key, key))
            if vector is not None:
                out[row] = vector
        return out

    def covers(self, keys: list[str]) -> np.ndarray:
        """Coverage, through the same resolver ``embed`` uses.

        These two must agree. If ``covers`` said False where ``embed`` found a vector, the token
        would be masked and the work wasted; the other way round, the model would read a zero row
        as data.
        """
        if self.resolver is not None and self._embeddings:
            resolution = self.resolver.resolve(keys, set(self._embeddings))
            lookup = resolution.resolved
        else:
            lookup = {}
        return np.array(
            [lookup.get(key, key) in self._embeddings for key in keys], dtype=bool
        )


class ESMCSequence(ConditioningSource):
    """ESM-C protein-language embedding of the target gene's product.

    The only layer that needs no curation, so it covers genes the knowledge bases miss.

    Args:
        embeddings: Path to a cached ``{gene: vector}`` store (``.npz`` or ``.pt``).
        dim: Embedding width of the ESM-C variant used.
        pooling: How per-residue embeddings were pooled (``"mean"`` or ``"cls"``).
    """

    key_kind = "target_gene"
    name = "esmc"

    def __init__(
        self,
        embeddings: str | Path | None = None,
        dim: int = 960,
        pooling: str = "mean",
    ) -> None:
        self.path = Path(embeddings) if embeddings else None
        self.dim = dim
        self.pooling = pooling
        self._embeddings: dict[str, np.ndarray] = {}
        if self.path is not None:
            self.load(self.path)

    def load(self, path: str | Path) -> ESMCSequence:
        """Load cached per-gene embeddings."""
        raise NotImplementedError

    def embed(self, keys: list[str]) -> np.ndarray:
        raise NotImplementedError

    def covers(self, keys: list[str]) -> np.ndarray:
        return np.array([key in self._embeddings for key in keys], dtype=bool)
