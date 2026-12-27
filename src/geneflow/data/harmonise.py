"""Harmonising several datasets onto one gene space.

The encoder is gene-set agnostic, but the decoder is not: its output dimension *is* a gene
list, and a loss computed against two different gene lists is not one loss. So before any
dataset can join training, every dataset's expression matrix has to be reindexed onto one
shared feature set.

Which feature set is a choice with consequences, so it is spelled out rather than assumed:

* ``INTERSECTION`` — only genes every dataset measured. Honest, and the decoder is never asked
  to predict a gene a dataset could not have observed. Costs coverage: each dataset dropped from
  the intersection shrinks it, and a single narrow panel can gut it.
* ``UNION`` — every gene any dataset measured, missing ones filled. Keeps coverage, but a filled
  gene is a *fabricated observation*: the decoder learns "unmeasured means zero", which is not
  what zero means. Only defensible together with a mask that keeps filled entries out of the
  loss (see :attr:`GeneSpace.observed_mask`).
* ``REFERENCE`` — one dataset's gene list is the truth and the others are reindexed onto it.
  The right choice when one dataset is the target (the challenge's own panel, say) and the
  others are extra training signal.

``min_datasets`` relaxes the intersection: a gene is kept if at least that many datasets
measured it. ``min_datasets=len(datasets)`` is the intersection; ``1`` is the union.

Before any of that can happen the datasets have to be *speaking* the same language, which they
are not: some index ``var`` by symbol with the Ensembl ID in a column, some the other way round.
:func:`resolve_feature_names` is the translation step, and :func:`deduplicate_features` deals
with what translation creates — several Ensembl IDs mapping to one symbol, and genes with no
symbol at all.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from geneflow.data.registry import VarKeys


class GeneSpacePolicy(str, Enum):
    """How the shared gene space is chosen."""

    INTERSECTION = "intersection"
    UNION = "union"
    REFERENCE = "reference"


@dataclass(frozen=True)
class GeneSpace:
    """The shared feature set, plus what each dataset actually contributes to it.

    Attributes:
        genes: The shared gene list, in a stable order. This is the decoder's output space.
        policy: How it was built.
        per_dataset_genes: Each dataset's own gene list, as given.
    """

    genes: list[str]
    policy: GeneSpacePolicy
    per_dataset_genes: Mapping[str, list[str]] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.genes)

    def coverage(self, dataset: str) -> float:
        """Fraction of the shared space that ``dataset`` actually measured.

        Worth looking at before training: a dataset covering 40% of the gene space contributes
        60% filled values, and under :attr:`GeneSpacePolicy.UNION` those are invented.
        """
        own = set(self.per_dataset_genes[dataset])
        if not self.genes:
            return 0.0
        return sum(gene in own for gene in self.genes) / len(self.genes)

    def missing(self, dataset: str) -> list[str]:
        """Genes in the shared space that ``dataset`` never measured, in shared-space order."""
        own = set(self.per_dataset_genes[dataset])
        return [gene for gene in self.genes if gene not in own]

    def observed_mask(self, dataset: str) -> np.ndarray:
        """Boolean mask over :attr:`genes`, True where ``dataset`` measured the gene.

        Multiply the reconstruction loss by this and a filled gene stops being a training
        target. Under ``UNION`` this is the difference between "we did not measure it" and "we
        measured zero"; without it the decoder is trained on fiction.
        """
        own = set(self.per_dataset_genes[dataset])
        return np.array([gene in own for gene in self.genes], dtype=bool)

    def summary(self) -> dict[str, object]:
        """A small dict for logging: size, policy and per-dataset coverage."""
        return {
            "n_genes": len(self.genes),
            "policy": self.policy.value,
            "coverage": {name: round(self.coverage(name), 4) for name in self.per_dataset_genes},
        }


def build_gene_space(
    per_dataset_genes: Mapping[str, Sequence[str]],
    policy: GeneSpacePolicy | str = GeneSpacePolicy.INTERSECTION,
    reference: str | None = None,
    min_datasets: int | None = None,
) -> GeneSpace:
    """Choose the shared gene space over several datasets.

    Args:
        per_dataset_genes: Gene symbols per dataset name. Duplicates within a dataset are
            collapsed; order within a dataset does not matter, the result is sorted so that two
            runs over the same datasets agree.
        policy: See :class:`GeneSpacePolicy`.
        reference: Dataset whose gene list to adopt. Required for ``REFERENCE``.
        min_datasets: Keep a gene measured by at least this many datasets. Overrides the
            policy's own threshold; ignored for ``REFERENCE``.

    Returns:
        The :class:`GeneSpace`.

    Raises:
        ValueError: If no datasets are given, if ``REFERENCE`` names a dataset that is not
            there, or if the resulting space is empty — an empty intersection is a silent
            disaster downstream, so it fails here instead.
    """
    if not per_dataset_genes:
        raise ValueError("no datasets given; the shared gene space needs at least one")

    policy = GeneSpacePolicy(policy)
    owned = {name: sorted(set(genes)) for name, genes in per_dataset_genes.items()}

    if policy is GeneSpacePolicy.REFERENCE:
        if reference is None:
            raise ValueError("policy 'reference' needs reference=<dataset name>")
        if reference not in owned:
            raise ValueError(
                f"reference dataset {reference!r} is not among {sorted(owned)}"
            )
        genes = list(owned[reference])
    else:
        threshold = min_datasets
        if threshold is None:
            threshold = 1 if policy is GeneSpacePolicy.UNION else len(owned)
        if threshold < 1:
            raise ValueError(f"min_datasets must be at least 1, got {threshold}")
        counts: dict[str, int] = {}
        for genes_of_one in owned.values():
            for gene in genes_of_one:
                counts[gene] = counts.get(gene, 0) + 1
        genes = sorted(gene for gene, n in counts.items() if n >= threshold)

    if not genes:
        raise ValueError(
            f"the {policy.value} gene space over {sorted(owned)} is empty; check that the "
            "datasets use the same gene naming (symbols vs Ensembl IDs is the usual cause)"
        )
    return GeneSpace(genes=genes, policy=policy, per_dataset_genes=owned)


#: Values that mean "this gene has no name in this file". Pandas writes NaN, HDF5 round-trips
#: it as the string "nan", and some of the GSE264667 rows are simply blank.
_MISSING_NAMES = {"", "nan", "none", "null", "na", "n/a", "-"}


def _is_missing(name: object) -> bool:
    if name is None:
        return True
    if isinstance(name, float) and np.isnan(name):
        return True
    return str(name).strip().lower() in _MISSING_NAMES


def resolve_feature_names(
    index: Sequence[str],
    columns: Mapping[str, Sequence[str]],
    var_keys: VarKeys,
) -> list[str]:
    """Translate one file's ``var`` into the feature space its spec asks for.

    The naming is taken from :class:`~geneflow.data.registry.VarKeys` rather than sniffed from
    the values, because sniffing is right until it is not: a file of symbols beginning with
    ``ENSG``-like identifiers, or an Ensembl column that happens to hold versioned IDs, and the
    failure is a silently empty gene space rather than an exception.

    Where the requested naming lives in a column, rows the column leaves blank fall back to the
    index value. Dropping them instead would shift every later column by one; keeping the raw
    index at least means the gene is identifiable and simply fails to intersect with anything.

    Args:
        index: ``var_names`` as stored, length ``n_genes``.
        columns: Other ``var`` columns, by name. Only the one column the spec names is read.
        var_keys: Which naming the index holds and which to resolve to.

    Returns:
        Gene names in the requested space, length ``n_genes``, index order preserved.

    Raises:
        ValueError: If the requested naming is neither the index nor a column that is present.
            Loudly, because the alternative is an all-fallback feature axis that looks fine
            until the intersection with another dataset comes out empty.
    """
    index = [str(value) for value in index]
    column = var_keys.resolved_column
    if column is None:
        return index
    if column not in columns:
        raise ValueError(
            f"var has no column {column!r}, so its {var_keys.index} index cannot be resolved to "
            f"{var_keys.feature_space}s; var columns are {sorted(columns)}"
        )
    values = list(columns[column])
    if len(values) != len(index):
        raise ValueError(
            f"var column {column!r} has {len(values)} entries but the index has {len(index)}"
        )
    return [
        index[i] if _is_missing(value) else str(value).strip()
        for i, value in enumerate(values)
    ]


def deduplicate_features(names: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """Collapse repeated feature names to the first column that carries each.

    Resolving Ensembl IDs to symbols creates duplicates: several IDs legitimately map to one
    symbol, and the GSE264667 files carry a few. A duplicated feature name makes the shared gene
    space ambiguous — :func:`geneflow.data.preprocessing.align_genes` refuses it outright — so
    one column has to be chosen.

    Keeping the first occurrence is a choice, not the right answer. Summing the duplicates would
    be defensible too, and is deliberately not done here: it would quietly change the counts, and
    which Ensembl ID of a pair is the expressed one is a biology question this loader has no
    business answering. The returned mask makes the drop visible and countable.

    Args:
        names: Resolved feature names, possibly with repeats.

    Returns:
        ``(unique_names, keep_mask)``, where ``keep_mask`` selects the columns to keep from the
        original matrix and ``unique_names`` names them in that order.
    """
    keep = np.zeros(len(names), dtype=bool)
    seen: set[str] = set()
    unique: list[str] = []
    for i, name in enumerate(names):
        text = str(name)
        if text in seen:
            continue
        seen.add(text)
        keep[i] = True
        unique.append(text)
    return unique, keep


def detect_gene_naming(genes: Sequence[str]) -> str:
    """Guess whether a gene list is Ensembl IDs or symbols.

    An empty intersection almost always means one dataset ships ``ENSG...`` and another ships
    ``TP53``. Cheap to check, and the error message is much better for it.

    Returns:
        ``"ensembl"``, ``"symbol"`` or ``"mixed"``.
    """
    if not genes:
        return "symbol"
    ensembl = sum(str(gene).startswith("ENSG") for gene in genes)
    if ensembl == len(genes):
        return "ensembl"
    if ensembl == 0:
        return "symbol"
    return "mixed"
