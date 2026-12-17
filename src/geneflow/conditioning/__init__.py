"""Conditioning: what the velocity field knows besides the cell it is transporting.

Two families, following the poster:

* **cell-line context** — cell embeddings and transcription-factor activity, computed from the
  line's own control cells, so it is available for a context the model has never seen;
* **target gene** — knowledge layers about the knocked-down gene, led by the STRING interactome
  embedding, plus GO terms, DepMap co-dependency and ESM-C sequence.
"""

from geneflow.conditioning.assembler import ConditioningAssembler, ConditioningVector
from geneflow.conditioning.base import ConditioningSource
from geneflow.conditioning.cell_context import CellEmbeddingContext, TFActivityContext
from geneflow.conditioning.gene_knowledge import (
    DepMapCoDependency,
    ESMCSequence,
    GOTerms,
    STRINGInteractome,
)

__all__ = [
    "ConditioningSource",
    "CellEmbeddingContext",
    "TFActivityContext",
    "STRINGInteractome",
    "GOTerms",
    "DepMapCoDependency",
    "ESMCSequence",
    "ConditioningAssembler",
    "ConditioningVector",
]
