"""Assembling the conditioning vector ``c``.

Blocks are concatenated in a fixed order, each with a coverage flag appended, and the layout is
recorded so that a block can be ablated or zeroed by name — which is how the poster's question
("what does each knowledge layer buy?") gets answered.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from geneflow.conditioning.base import ConditioningSource


@dataclass
class ConditioningVector:
    """A batch of conditioning vectors and their layout.

    Attributes:
        values: Shape ``(batch, dim)``, dtype float32.
        layout: ``{source_name: (start, stop)}`` column ranges into ``values``.
    """

    values: torch.Tensor
    layout: dict[str, tuple[int, int]]

    @property
    def dim(self) -> int:
        return int(self.values.shape[-1])

    def block(self, name: str) -> torch.Tensor:
        """The columns belonging to one source."""
        start, stop = self.layout[name]
        return self.values[..., start:stop]

    def zero_block(self, name: str) -> ConditioningVector:
        """A copy with one source's block zeroed, for ablations."""
        start, stop = self.layout[name]
        values = self.values.clone()
        values[..., start:stop] = 0.0
        return ConditioningVector(values=values, layout=dict(self.layout))


class ConditioningAssembler:
    """Turns ``(cell_line, target_gene)`` pairs into conditioning vectors.

    Args:
        sources: The conditioning sources to concatenate, in order.
        append_coverage: Append a 0/1 flag per source saying whether it had an entry. Without it
            the model cannot distinguish a missing annotation from a zero embedding.
        standardise: Standardise each block to zero mean and unit variance over the training
            keys, so that a 960-wide ESM-C block does not drown a 64-wide DepMap block.
    """

    def __init__(
        self,
        sources: list[ConditioningSource],
        append_coverage: bool = True,
        standardise: bool = True,
    ) -> None:
        self.sources = list(sources)
        self.append_coverage = append_coverage
        self.standardise = standardise
        self._stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def dim(self) -> int:
        """Total width of the assembled vector."""
        width = sum(source.dim for source in self.sources)
        if self.append_coverage:
            width += len(self.sources)
        return width

    @property
    def layout(self) -> dict[str, tuple[int, int]]:
        """Column ranges per source, in assembly order."""
        layout: dict[str, tuple[int, int]] = {}
        start = 0
        for source in self.sources:
            layout[source.name] = (start, start + source.dim)
            start += source.dim
        if self.append_coverage:
            layout["_coverage"] = (start, start + len(self.sources))
        return layout

    def fit(self, cell_lines: list[str], target_genes: list[str]) -> ConditioningAssembler:
        """Compute per-block standardisation statistics over the training keys."""
        raise NotImplementedError(
            "ConditioningAssembler.fit: embed the training keys per source and store per-block "
            "mean and std."
        )

    def assemble(
        self,
        cell_lines: list[str],
        target_genes: list[str],
        device: torch.device | str = "cpu",
    ) -> ConditioningVector:
        """Build conditioning vectors for a batch.

        Args:
            cell_lines: One cell line per row.
            target_genes: One target gene per row, same length.
            device: Where to place the resulting tensor.
        """
        if len(cell_lines) != len(target_genes):
            raise ValueError("cell_lines and target_genes must have the same length")
        raise NotImplementedError(
            "ConditioningAssembler.assemble: embed each source with the right key kind, "
            "standardise, append coverage flags and concatenate."
        )
