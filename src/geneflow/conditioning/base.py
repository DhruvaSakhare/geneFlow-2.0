"""The conditioning-source interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ConditioningSource(ABC):
    """A named block of the conditioning vector ``c``.

    Sources are keyed either by cell line or by target gene; ``key_kind`` says which, so the
    assembler knows what to pass to :meth:`embed`.
    """

    #: Short name, used in configs and in the assembler's output layout.
    name: str
    #: ``"cell_line"`` or ``"target_gene"``.
    key_kind: str
    #: Width of this block.
    dim: int

    @abstractmethod
    def embed(self, keys: list[str]) -> np.ndarray:
        """Embed a batch of keys.

        Args:
            keys: Cell line names or gene symbols, depending on :attr:`key_kind`.

        Returns:
            Shape ``(len(keys), dim)``, dtype float32. Rows for keys this source has no entry for
            are zero, and :meth:`covers` reports them as missing.
        """

    def covers(self, keys: list[str]) -> np.ndarray:
        """Boolean mask of which keys this source actually has an entry for.

        Coverage is not cosmetic: STRING, GO, DepMap and ESM-C each miss a different slice of
        target genes, and a model that cannot tell a zero block from a genuinely zero embedding
        will learn from the gaps.
        """
        raise NotImplementedError
