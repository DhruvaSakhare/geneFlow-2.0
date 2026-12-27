"""Text embedding backends and the on-disk cache behind them.

The paper conditioning layer needs one vector per source publication, and a paper is long: the
KOLF2.1J atlas text alone runs well past any embedding model's context. So the pipeline here is
always the same — chunk, embed each chunk, mean-pool, L2-normalise — and only the backend
changes. The backend is pluggable on purpose: the embedding model is a confound for the layer's
whole claim (a conditioning token is only as informative as the text encoder that made it), so
it has to be swappable and recorded, not baked in.

Every embedding is cached to disk keyed by the backend's signature and a hash of the exact text.
Re-running training must never re-pay an API call or a GPU load, and a cache entry made with a
different model must never be read back as if it came from this one.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

__all__ = [
    "TextEmbedder",
    "HashingEmbedder",
    "SentenceTransformerEmbedder",
    "VoyageEmbedder",
    "EmbeddingCache",
    "chunk_text",
    "get_embedder",
    "embed_document",
]


def chunk_text(text: str, max_chars: int = 4000, overlap: int = 400) -> list[str]:
    """Split a paper into overlapping chunks on paragraph boundaries where possible.

    Args:
        text: The paper text.
        max_chars: Soft upper bound on chunk length. Characters rather than tokens, because the
            tokenizer differs per backend and the bound only has to be safe, not tight.
        overlap: Characters of the previous chunk repeated at the start of the next, so a
            sentence split across a boundary still appears whole somewhere.

    Returns:
        Chunks in order. Empty input gives an empty list.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap must be non-negative and smaller than max_chars")

    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) + 2 > max_chars:
            chunks.append(current)
            current = (current[-overlap:] + "\n\n" + paragraph) if overlap else paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
        while len(current) > max_chars:
            # A single paragraph longer than the bound (a table dump, a methods block with no
            # blank lines) still has to be cut somewhere.
            chunks.append(current[:max_chars])
            current = current[max_chars - overlap :] if overlap else current[max_chars:]
    if current.strip():
        chunks.append(current)
    return chunks


class TextEmbedder(ABC):
    """A text encoder that turns strings into fixed-width vectors.

    Implementations are not interchangeable in quality, only in interface: :attr:`signature`
    records which one produced a cached vector so that mixing them is impossible.
    """

    #: Short backend name, as used in configs.
    backend: str
    #: Output width.
    dim: int

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of strings.

        Returns:
            Shape ``(len(texts), dim)``, dtype float32.
        """

    @property
    def signature(self) -> str:
        """Identity of this encoder, part of every cache key."""
        return f"{self.backend}:{self.dim}"


class HashingEmbedder(TextEmbedder):
    """A deterministic hashed bag-of-words encoder.

    Not a language model and not semantic: two papers that say the same thing in different words
    get different vectors. It exists so that the layer, its cache and the ablation machinery can
    be tested and run in CI with no model download, no API key and no network, and so that a
    pipeline failure is never silently papered over by a random vector. Do not report results
    produced with this backend as a literature-embedding ablation.

    Args:
        dim: Number of hash buckets.
        ngram: Token n-gram size.
    """

    backend = "hashing"

    def __init__(self, dim: int = 256, ngram: int = 1) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        if ngram <= 0:
            raise ValueError("ngram must be positive")
        self.dim = int(dim)
        self.ngram = int(ngram)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            if self.ngram == 1:
                grams = tokens
            else:
                span = self.ngram
                grams = [
                    " ".join(tokens[i : i + span]) for i in range(len(tokens) - span + 1)
                ]
            for gram in grams:
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                index = int.from_bytes(digest[:4], "big") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                out[row, index] += sign
        return out

    @property
    def signature(self) -> str:
        return f"hashing:{self.dim}:{self.ngram}"


class SentenceTransformerEmbedder(TextEmbedder):
    """A local sentence-transformers model, the default real backend.

    Runs offline once the weights are cached, which matters on the cluster. For paper text a
    biomedical model is usually the better choice than a general one — e.g.
    ``pritamdeka/S-PubMedBert-MS-MARCO`` — at the cost of a shorter context per chunk.

    Args:
        model: Hugging Face model id.
        dim: Expected output width, checked against the loaded model.
        device: Torch device string, or ``None`` to let sentence-transformers choose.
        batch_size: Chunks per forward pass.
    """

    backend = "sentence_transformers"

    def __init__(
        self,
        model: str = "sentence-transformers/all-mpnet-base-v2",
        dim: int | None = None,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self.dim = int(dim) if dim else 0

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise ImportError(
                    "the sentence_transformers backend needs `pip install sentence-transformers`; "
                    "use embedder: hashing for a dependency-free run"
                ) from exc
            self._model = SentenceTransformer(self.model_name, device=self.device)
            width = int(self._model.get_sentence_embedding_dimension())
            if self.dim and self.dim != width:
                raise ValueError(f"{self.model_name} emits {width} dims, config says {self.dim}")
            self.dim = width
        return self._model

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        model = self._load()
        vectors = model.encode(
            texts, batch_size=self.batch_size, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)

    @property
    def signature(self) -> str:
        return f"sentence_transformers:{self.model_name}"


class VoyageEmbedder(TextEmbedder):
    """Voyage AI embeddings, for when an API-grade text encoder is wanted.

    Needs ``VOYAGE_API_KEY`` in the environment. The paper text is sent to a third-party service,
    which is fine for published papers and would not be for anything unpublished.

    Args:
        model: Voyage model name.
        dim: Expected output width.
        input_type: ``"document"`` for the corpus side of an asymmetric model.
    """

    backend = "voyage"

    def __init__(
        self,
        model: str = "voyage-3-large",
        dim: int = 1024,
        input_type: str = "document",
    ) -> None:
        self.model_name = model
        self.dim = int(dim)
        self.input_type = input_type
        self._client = None

    def _load(self):
        if self._client is None:
            if not os.environ.get("VOYAGE_API_KEY"):
                raise RuntimeError("VOYAGE_API_KEY is not set")
            try:
                import voyageai
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise ImportError("the voyage backend needs `pip install voyageai`") from exc
            self._client = voyageai.Client()
        return self._client

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        client = self._load()
        result = client.embed(texts, model=self.model_name, input_type=self.input_type)
        vectors = np.asarray(result.embeddings, dtype=np.float32)
        if vectors.shape[1] != self.dim:
            raise ValueError(
                f"{self.model_name} emits {vectors.shape[1]} dims, expected {self.dim}"
            )
        return vectors

    @property
    def signature(self) -> str:
        return f"voyage:{self.model_name}:{self.input_type}"


_BACKENDS: dict[str, type[TextEmbedder]] = {
    "hashing": HashingEmbedder,
    "sentence_transformers": SentenceTransformerEmbedder,
    "voyage": VoyageEmbedder,
}


def get_embedder(backend: str, **kwargs: object) -> TextEmbedder:
    """Construct a backend by name.

    Args:
        backend: ``"hashing"``, ``"sentence_transformers"`` or ``"voyage"``.
        **kwargs: Passed to the backend; ``None`` values are dropped so a config can leave a
            field unset without overriding the backend's own default.
    """
    try:
        cls = _BACKENDS[backend]
    except KeyError:
        raise KeyError(f"unknown embedder {backend!r}; have {sorted(_BACKENDS)}") from None
    accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
    supplied = {k: v for k, v in kwargs.items() if v is not None}
    unexpected = sorted(set(supplied) - accepted)
    if unexpected:
        raise TypeError(
            f"the {backend!r} embedder takes no {unexpected}; it accepts {sorted(accepted)}"
        )
    return cls(**supplied)  # type: ignore[arg-type]


class EmbeddingCache:
    """Vectors on disk, keyed by encoder signature and exact text.

    Args:
        directory: Where to keep the cache. ``None`` disables caching entirely, which is what
            tests that want to exercise the encoder itself use.
    """

    def __init__(self, directory: str | Path | None) -> None:
        self.directory = Path(directory) if directory is not None else None

    @property
    def enabled(self) -> bool:
        return self.directory is not None

    def key(self, signature: str, text: str) -> str:
        digest = hashlib.sha256()
        digest.update(signature.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(text.encode("utf-8"))
        return digest.hexdigest()

    def _path(self, key: str) -> Path:
        assert self.directory is not None
        return self.directory / f"{key}.npy"

    def get(self, signature: str, text: str) -> np.ndarray | None:
        """The cached vector, or None."""
        if not self.enabled:
            return None
        path = self._path(self.key(signature, text))
        if not path.exists():
            return None
        return np.load(path).astype(np.float32)

    def put(self, signature: str, text: str, vector: np.ndarray, meta: dict | None = None) -> None:
        """Store a vector, and a sidecar recording what produced it."""
        if not self.enabled:
            return
        assert self.directory is not None
        self.directory.mkdir(parents=True, exist_ok=True)
        key = self.key(signature, text)
        np.save(self._path(key), np.asarray(vector, dtype=np.float32))
        record = {"signature": signature, "chars": len(text), **(meta or {})}
        (self.directory / f"{key}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def embed_document(
    text: str,
    embedder: TextEmbedder,
    cache: EmbeddingCache | None = None,
    max_chars: int = 4000,
    overlap: int = 400,
    meta: dict | None = None,
) -> np.ndarray:
    """Embed one long document: chunk, embed, mean-pool, L2-normalise.

    Pooling is a mean over chunks, which weights a long methods section as heavily as a short
    abstract. That is deliberate for this layer — the experimental design is the part we want the
    token to carry — but it is also why :class:`~geneflow.conditioning.literature.PaperCorpus`
    lets you embed named sections only.

    Args:
        text: The document.
        embedder: Backend to use.
        cache: Where to look before embedding and store after. ``None`` skips the cache.
        max_chars: Chunk size.
        overlap: Chunk overlap.
        meta: Extra fields for the cache sidecar, e.g. the paper id.

    Returns:
        Shape ``(dim,)``, float32, unit norm. A document with no text raises.
    """
    text = text.strip()
    if not text:
        raise ValueError("cannot embed empty text")

    if cache is not None:
        hit = cache.get(embedder.signature, text)
        if hit is not None:
            return hit

    chunks = chunk_text(text, max_chars=max_chars, overlap=overlap)
    vectors = np.asarray(embedder.embed_texts(chunks), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError(f"{embedder.backend} returned {vectors.shape} for {len(chunks)} chunks")

    pooled = vectors.mean(axis=0)
    norm = float(np.linalg.norm(pooled))
    if norm > 0:
        pooled = pooled / norm
    pooled = pooled.astype(np.float32)

    if cache is not None:
        cache.put(embedder.signature, text, pooled, meta={"chunks": len(chunks), **(meta or {})})
    return pooled
