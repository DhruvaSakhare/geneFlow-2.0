"""Conditioning: what the velocity field knows besides the cell it is transporting.

Two families, following the poster:

* **cell-line context** — cell embeddings and transcription-factor activity, computed from the
  line's own control cells, so it is available for a context the model has never seen;
* **target gene** — knowledge layers about the knocked-down gene, led by the STRING interactome
  in two forms (frozen SPACE embeddings, and a GNN over the graph trained with the flow), plus
  GO terms, DepMap co-dependency and ESM-C sequence.

A third, narrower family sits beside them: **the source paper** — one text embedding per
publication behind a dataset, describing the cellular context and the experimental design
(:mod:`geneflow.conditioning.literature`). It is dataset-level rather than per gene, so it
has as many distinct values as we have papers; read its ablation with that in mind.
"""

from geneflow.conditioning.assembler import ConditioningAssembler, ConditioningVector
from geneflow.conditioning.base import ConditioningSource
from geneflow.conditioning.cell_context import CellEmbeddingContext, TFActivityContext
from geneflow.conditioning.gene_knowledge import (
    DepMapCoDependency,
    ESMCSequence,
    GOTerms,
    SPACEEmbedding,
)
from geneflow.conditioning.graph import GeneGraph, load_collectri_graph, load_string_graph
from geneflow.conditioning.literature import PaperContext, PaperCorpus, PaperRecord
from geneflow.conditioning.text_embedding import (
    EmbeddingCache,
    TextEmbedder,
    embed_document,
    get_embedder,
)
from geneflow.conditioning.tokens import ConditioningTokens

__all__ = [
    "ConditioningSource",
    "CellEmbeddingContext",
    "TFActivityContext",
    "SPACEEmbedding",
    "GOTerms",
    "DepMapCoDependency",
    "ESMCSequence",
    "PaperContext",
    "PaperCorpus",
    "PaperRecord",
    "TextEmbedder",
    "EmbeddingCache",
    "get_embedder",
    "embed_document",
    "ConditioningAssembler",
    "ConditioningVector",
    "ConditioningTokens",
    "GeneGraph",
    "load_string_graph",
    "load_collectri_graph",
]
