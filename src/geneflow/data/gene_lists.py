"""One reader for the JSON gene lists, so two callers cannot disagree about what a file says.

The held-out sets are written as keyed objects rather than bare lists --
``kolf_novel_perturbations.json`` is ``{"perturbations": [...], "usable": 303,
"share_usable": 0.099}`` -- because the count and the
share are worth keeping beside the names. That shape is a trap for a caller that reaches for
``json.loads`` and gets a set of three dictionary keys instead of 303 gene symbols, with no error:
a plausible-looking run over the wrong genes.

This module exists because that nearly happened. ``scripts/run_baselines.py`` already unwrapped the
object correctly and a second script reimplemented the read as ``set(json.loads(text))``, which
would have converted on the keys. Two readers of one format drift; one reader cannot.
"""

from __future__ import annotations

import json
from pathlib import Path

#: Keys that hold the gene names, in the order they are tried. A file carrying more than one of
#: these is ambiguous about which list is meant, and is refused rather than resolved by order.
GENE_LIST_KEYS = ("genes", "perturbations", "novel_usable")


def read_gene_list(path: str | Path | None) -> list[str] | None:
    """Gene symbols from a JSON file, accepting a bare list or the usual keyed objects.

    Returns ``None`` for ``None``, so callers can pass an optional argument straight through.

    Raises:
        ValueError: if the file carries no names, or if it carries several of
            :data:`GENE_LIST_KEYS` and so does not say which list is meant.
    """
    if path is None:
        return None
    path = Path(path)
    payload = json.loads(path.read_text())

    if isinstance(payload, dict):
        present = [key for key in GENE_LIST_KEYS if key in payload]
        if not present:
            raise ValueError(
                f"{path} is an object with keys {sorted(payload)} and none of them is a gene "
                f"list ({', '.join(GENE_LIST_KEYS)}). Reading its keys as gene names would "
                "produce a run over the wrong genes and no error."
            )
        if len(present) > 1:
            raise ValueError(
                f"{path} carries several gene lists ({present}); which one is meant is not "
                "something this reader should decide by key order."
            )
        payload = payload[present[0]]

    if not isinstance(payload, list):
        raise ValueError(f"{path} holds {type(payload).__name__}, not a list of gene names")
    genes = [str(gene) for gene in payload]
    if not genes:
        raise ValueError(f"{path} carries no gene names")
    return genes
