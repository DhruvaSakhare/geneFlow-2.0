"""Build the paper conditioning layer's embedding cache.

One text embedding per source publication, written to disk so training never pays for the
encoder again. Unlike the other asset scripts here this one really runs: the paper text is the
only input, and everything else is in :mod:`geneflow.conditioning.literature`.

    python scripts/embed_papers.py --manifest data/papers/manifest.yaml \
        --backend sentence_transformers --model pritamdeka/S-PubMedBert-MS-MARCO

Run it again after editing the manifest or the text. Cache keys include a hash of the exact text
and the backend's signature, so an edited paper is re-embedded and a different model never reads
another model's vectors.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from geneflow.conditioning.literature import PaperContext, PaperCorpus
from geneflow.utils.logging import get_logger

logger = get_logger("embed_papers")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/papers/manifest.yaml"))
    parser.add_argument(
        "--backend",
        default="hashing",
        choices=["hashing", "sentence_transformers", "voyage"],
        help="hashing is deterministic and dependency-free, for testing the pipeline only",
    )
    parser.add_argument("--model", default=None, help="model id, for backends that take one")
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/paper_embeddings"))
    parser.add_argument(
        "--sections",
        nargs="*",
        default=None,
        help="sections to embed, in order; default embeds every section a paper has",
    )
    parser.add_argument("--chunk-chars", type=int, default=4000)
    parser.add_argument("--chunk-overlap", type=int, default=400)
    args = parser.parse_args()

    corpus = PaperCorpus.from_manifest(args.manifest)
    logger.info("%d papers in %s", len(corpus), args.manifest)
    missing = corpus.without_text()
    if missing:
        logger.warning(
            "no text yet for %s; their cell lines will get a masked token", ", ".join(missing)
        )

    context = PaperContext(
        corpus=corpus,
        backend=args.backend,
        model=args.model,
        cache_dir=args.cache_dir,
        dim=args.dim,
        sections=args.sections,
        chunk_chars=args.chunk_chars,
        chunk_overlap=args.chunk_overlap,
    ).build()

    lines = sorted(corpus.by_cell_line())
    covered = context.covers(lines)
    logger.info("embedded %d papers at dim=%d", context.n_embedded, context.dim)
    for line, ok in zip(lines, covered, strict=True):
        record = context.paper_for(line)
        logger.info(
            "  %-12s %s %s", line, record.id if record else "-", "" if ok else "(no text, masked)"
        )
    logger.info("cache: %s", args.cache_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
