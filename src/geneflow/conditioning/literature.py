"""The paper conditioning layer: what the publication says about the data it produced.

Every other conditioning layer describes a cell line or a gene. This one describes the
*experiment*: the paper that produced each dataset states the cellular context, the CRISPRi
system and guide design, the day of harvest, the sequencing depth, the batch structure — things
that shape the perturbation response we are asked to predict and that appear nowhere in the
count matrix. geneFlow trains across datasets from different labs, so this is also the layer
that can tell the model that two populations differ because the protocols differed.

Shape of the layer, following the rest of the conditioning design:

* one text embedding per source paper, attached to every cell line that paper's dataset
  contributed, so it arrives as dataset-level context;
* the text itself lives in data files under ``data/papers/``, never in the code, so the corpus
  can grow with the thesis datasets without a code change;
* the embedding backend is pluggable (:mod:`geneflow.conditioning.text_embedding`) and every
  vector is cached to disk keyed by the backend's signature;
* a cell line with no paper degrades to a masked token — the cross-attention simply does not
  attend to it — rather than failing or quietly feeding the model a zero it cannot distinguish
  from a real embedding.

A caution worth keeping in the thesis text: with on the order of eight source papers, this layer
has at most eight distinct values. It cannot be evaluated the way a per-gene layer can, and under
leave-one-cell-line-out it is close to a held-out-context indicator. Treat it as context the
model may use for calibration across protocols, and expect the honest ablation to be small.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from geneflow.conditioning.base import ConditioningSource
from geneflow.conditioning.text_embedding import (
    EmbeddingCache,
    TextEmbedder,
    embed_document,
    get_embedder,
)

__all__ = ["PaperRecord", "PaperCorpus", "PaperContext"]

#: Section order used when no explicit selection is given. Methods-like sections come first
#: because they carry the experimental design, which is the part of a paper this layer is for.
DEFAULT_SECTIONS: tuple[str, ...] = ("context", "design", "perturbation", "readout", "abstract")


@dataclass
class PaperRecord:
    """One source publication and the datasets it produced.

    Attributes:
        id: Short identifier, e.g. ``kolf21j_atlas``. Also the cache sidecar's label.
        title: Paper title, for logs and tables.
        cell_lines: Cell lines whose data came from this paper. These are the keys the
            conditioning assembler will look up, so they must match the dataset's own naming.
        dataset: Optional dataset identifier, for the multi-dataset loader to key on.
        doi: DOI or URL, recorded so a result can be traced to its source.
        sections: ``{section_name: text}``. Keeping the paper split by section is what lets an
            experiment embed the methods alone, or the abstract alone, and compare.
        notes: Free text for us, never embedded.
    """

    id: str
    title: str = ""
    cell_lines: list[str] = field(default_factory=list)
    dataset: str | None = None
    doi: str | None = None
    sections: dict[str, str] = field(default_factory=dict)
    notes: str = ""

    @property
    def has_text(self) -> bool:
        return any(text.strip() for text in self.sections.values())

    def text(self, sections: tuple[str, ...] | list[str] | None = None) -> str:
        """The text to embed, sections concatenated in a fixed order.

        Args:
            sections: Which sections to include, in order. ``None`` uses
                :data:`DEFAULT_SECTIONS` followed by any further sections the record has, sorted,
                so the result does not depend on dict insertion order.
        """
        if sections is None:
            extra = sorted(set(self.sections) - set(DEFAULT_SECTIONS))
            order = [*DEFAULT_SECTIONS, *extra]
        else:
            order = list(sections)
        parts = []
        for name in order:
            body = self.sections.get(name, "").strip()
            if body:
                parts.append(f"## {name}\n{body}")
        head = f"# {self.title}".strip()
        return "\n\n".join([head, *parts]).strip() if parts else ""


class PaperCorpus:
    """The set of source papers, loaded from data files.

    The manifest is YAML so that a paper can be added by dropping in a text file and three lines
    of metadata. Section text may be inline (short, e.g. an abstract) or in a separate file next
    to the manifest (long, e.g. a methods dump from the PDF), which keeps full paper text out of
    the repository's diffs.

    Example manifest entry::

        papers:
          - id: kolf21j_atlas
            title: A perturbation cell atlas of human induced pluripotent stem cells
            dataset: kolf21j
            doi: 10.1101/...
            cell_lines: [KOLF2.1J]
            sections:
              abstract: {file: kolf21j/abstract.txt}
              design: |
                CRISPRi, day 6 harvest, three batches, ...

    Args:
        records: The papers.
    """

    def __init__(self, records: list[PaperRecord] | None = None) -> None:
        self.records = list(records or [])

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self):
        return iter(self.records)

    @classmethod
    def from_manifest(cls, path: str | Path) -> PaperCorpus:
        """Read a manifest and resolve any section files relative to it.

        A section whose file is listed but missing from disk is left empty rather than raising:
        the point of the manifest is to declare which papers exist before their text has been
        collected, and a paper with no text yet degrades to a masked token.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"paper manifest not found: {path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        entries = raw.get("papers", [])
        if not isinstance(entries, list):
            raise ValueError(f"{path}: 'papers' must be a list")

        records = []
        for entry in entries:
            if "id" not in entry:
                raise ValueError(f"{path}: every paper needs an 'id'")
            sections: dict[str, str] = {}
            for name, value in (entry.get("sections") or {}).items():
                if isinstance(value, dict):
                    section_file = value.get("file")
                    if not section_file:
                        raise ValueError(f"{path}: section {name!r} of {entry['id']} has no 'file'")
                    resolved = (path.parent / section_file).resolve()
                    sections[name] = (
                        resolved.read_text(encoding="utf-8") if resolved.exists() else ""
                    )
                else:
                    sections[name] = str(value)
            records.append(
                PaperRecord(
                    id=str(entry["id"]),
                    title=str(entry.get("title", "")),
                    cell_lines=[str(line) for line in entry.get("cell_lines", [])],
                    dataset=entry.get("dataset"),
                    doi=entry.get("doi"),
                    sections=sections,
                    notes=str(entry.get("notes", "")),
                )
            )
        ids = [record.id for record in records]
        if len(set(ids)) != len(ids):
            duplicates = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"{path}: duplicate paper ids {duplicates}")
        return cls(records)

    def by_cell_line(self) -> dict[str, PaperRecord]:
        """``{cell_line: record}``.

        A cell line claimed by two papers is an error rather than a silent last-one-wins: if the
        same line appears in two datasets, the layer's unit is the dataset, not the line, and the
        manifest has to say which.
        """
        mapping: dict[str, PaperRecord] = {}
        for record in self.records:
            for line in record.cell_lines:
                if line in mapping and mapping[line].id != record.id:
                    raise ValueError(
                        f"cell line {line!r} is claimed by both {mapping[line].id!r} and "
                        f"{record.id!r}; one line cannot have two source papers"
                    )
                mapping[line] = record
        return mapping

    def without_text(self) -> list[str]:
        """Ids of papers declared in the manifest whose text has not been collected yet."""
        return [record.id for record in self.records if not record.has_text]


class PaperContext(ConditioningSource):
    """Conditioning token built from an LLM embedding of each dataset's source paper.

    Keyed by cell line, because that is what the assembler passes; the value is dataset-level, so
    every line from the same paper gets the same vector. That is the honest shape of the
    information and it is why the token is cheap to ablate: dropping it asks whether knowing the
    protocol behind a context helps at all.

    Args:
        corpus: The papers. ``None`` means no corpus is configured, and every row is masked.
        embedder: Text encoder. ``None`` builds one from ``backend``/``model``.
        backend: Backend name if ``embedder`` is not given.
        model: Model id for backends that take one.
        cache_dir: Where embeddings are cached. ``None`` disables the cache.
        dim: Expected width. Required when the corpus is empty or has no text yet, since there is
            then nothing to infer it from and the tokenizer still needs a width.
        sections: Which paper sections to embed, in order. ``None`` embeds all of them.
        chunk_chars: Chunk size, passed to
            :func:`~geneflow.conditioning.text_embedding.embed_document`.
        chunk_overlap: Chunk overlap.
        fallback: What a cell line with no paper gets. ``"mask"`` (default) gives a zero vector
            that the tokenizer masks out, so the model never attends to it. ``"corpus_mean"``
            gives the mean of the known paper embeddings as an unmasked token, which is the right
            choice only if you want the model to treat an unknown protocol as an average one.
    """

    key_kind = "cell_line"
    name = "paper"

    def __init__(
        self,
        corpus: PaperCorpus | None = None,
        embedder: TextEmbedder | None = None,
        backend: str = "hashing",
        model: str | None = None,
        cache_dir: str | Path | None = None,
        dim: int | None = None,
        sections: tuple[str, ...] | list[str] | None = None,
        chunk_chars: int = 4000,
        chunk_overlap: int = 400,
        fallback: str = "mask",
    ) -> None:
        if fallback not in {"mask", "corpus_mean"}:
            raise ValueError(f"fallback must be 'mask' or 'corpus_mean', got {fallback!r}")
        self.corpus = corpus or PaperCorpus()
        self.embedder = embedder or get_embedder(backend, model=model, dim=dim)
        self.cache = EmbeddingCache(cache_dir)
        self.sections = tuple(sections) if sections else None
        self.chunk_chars = chunk_chars
        self.chunk_overlap = chunk_overlap
        self.fallback = fallback
        self.dim = int(dim) if dim else 0
        self._by_line: dict[str, np.ndarray] = {}
        self._by_paper: dict[str, np.ndarray] = {}
        self._fallback_vector: np.ndarray | None = None

    @classmethod
    def from_config(cls, cfg: dict, root: str | Path = ".") -> PaperContext:
        """Build from the ``conditioning.sources.paper`` block.

        Args:
            cfg: The source's config block.
            root: Directory that relative manifest and cache paths are resolved against.
        """
        root = Path(root)
        manifest = cfg.get("manifest")
        corpus = PaperCorpus.from_manifest(root / manifest) if manifest else PaperCorpus()
        cache_dir = cfg.get("cache_dir")
        return cls(
            corpus=corpus,
            backend=cfg.get("embedder", "hashing"),
            model=cfg.get("model"),
            cache_dir=(root / cache_dir) if cache_dir else None,
            dim=cfg.get("dim"),
            sections=cfg.get("sections"),
            chunk_chars=cfg.get("chunk_chars", 4000),
            chunk_overlap=cfg.get("chunk_overlap", 400),
            fallback=cfg.get("fallback", "mask"),
        )

    def build(self) -> PaperContext:
        """Embed every paper that has text, through the cache, and key the vectors by cell line.

        Returns self, so it can be chained in a factory. Papers with no text yet are skipped and
        reported by :meth:`~PaperCorpus.without_text`; their cell lines stay uncovered.
        """
        self._by_paper = {}
        for record in self.corpus:
            text = record.text(self.sections)
            if not text.strip():
                continue
            vector = embed_document(
                text,
                self.embedder,
                cache=self.cache if self.cache.enabled else None,
                max_chars=self.chunk_chars,
                overlap=self.chunk_overlap,
                meta={"paper_id": record.id, "doi": record.doi},
            )
            self._by_paper[record.id] = vector

        widths = {int(v.shape[0]) for v in self._by_paper.values()}
        if len(widths) > 1:
            raise ValueError(f"paper embeddings have mixed widths {sorted(widths)}")
        if widths:
            width = widths.pop()
            if self.dim and self.dim != width:
                raise ValueError(f"paper embeddings are {width}-wide, config says {self.dim}")
            self.dim = width
        if not self.dim:
            raise ValueError(
                "PaperContext has no embeddings and no configured dim, so the tokenizer has no "
                "width for this layer; set conditioning.sources.paper.dim or give the manifest "
                "some text"
            )

        self._by_line = {}
        for line, record in self.corpus.by_cell_line().items():
            if record.id in self._by_paper:
                self._by_line[line] = self._by_paper[record.id]

        if self.fallback == "corpus_mean" and self._by_paper:
            mean = np.mean(list(self._by_paper.values()), axis=0)
            norm = float(np.linalg.norm(mean))
            self._fallback_vector = (mean / norm if norm > 0 else mean).astype(np.float32)
        else:
            self._fallback_vector = None
        return self

    def embed(self, keys: list[str]) -> np.ndarray:
        if not self.dim:
            raise RuntimeError("call PaperContext.build() before embedding")
        out = np.zeros((len(keys), self.dim), dtype=np.float32)
        for row, key in enumerate(keys):
            if key in self._by_line:
                out[row] = self._by_line[key]
            elif self._fallback_vector is not None:
                out[row] = self._fallback_vector
        return out

    def covers(self, keys: list[str]) -> np.ndarray:
        if self._fallback_vector is not None:
            return np.ones(len(keys), dtype=bool)
        return np.array([key in self._by_line for key in keys], dtype=bool)

    @property
    def n_embedded(self) -> int:
        """How many papers have an embedding, i.e. had text to embed."""
        return len(self._by_paper)

    def paper_for(self, cell_line: str) -> PaperRecord | None:
        """Which paper a cell line's token comes from, for reporting."""
        return self.corpus.by_cell_line().get(cell_line)
