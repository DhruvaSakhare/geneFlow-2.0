"""Training on more than one dataset at once.

Everything here exists because KOLF2.1J and the seven-line CRISPRi collection cannot simply be
concatenated:

* **They are measured in different units.** KOLF2.1J cells are z-scored against their own
  batch's non-targeting controls; the seven lines are log1p counts. Stacking them trains one
  model on two distributions as if they were one. :func:`check_units` refuses that by default.
* **They are wildly different sizes.** 2.5M cells against seven lines of Perturb-seq means
  naive concatenation is a KOLF2.1J run with a rounding error of other cell lines attached.
  :func:`sampling_weights` is how that is chosen on purpose rather than by accident.
* **They are split differently.** One holds out a cell line, the other holds out
  perturbations. A joint run has to keep both held-out sides out, and say which dataset the
  reported number comes from. :class:`JointSplit` carries that.

The concatenation itself is deliberately thin: it indexes into member datasets and tags each
item with the dataset it came from, so the dataset is available as a conditioning token and as
a grouping key at evaluation time.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from torch.utils.data import Dataset

from geneflow.data.registry import DatasetSpec, qualify
from geneflow.data.splits import (
    ContextHeldOutSplit,
    HeldOutPerturbationSplit,
    PerturbationSplitSpec,
    SplitSpec,
)
from geneflow.models.predictor import ExperimentKey, PopulationData

#: How a dataset's share of each training batch is set.
WEIGHTING_SCHEMES = ("proportional", "equal", "sqrt", "explicit")


class MixedUnitsError(ValueError):
    """Raised when datasets measured in different units are joined without saying so."""


def check_units(specs: Sequence[DatasetSpec], allow_mixed: bool = False) -> str:
    """Check that the datasets are in the same units, and say which.

    A z-scored cell and a log1p cell are different quantities. Joint training over both is not
    automatically wrong — with a dataset token in the conditioning the model can learn the
    offset — but it is a claim that needs to be made deliberately, so it has to be switched on.

    Args:
        specs: The datasets about to be joined.
        allow_mixed: Permit mixed units. Set this only alongside a dataset conditioning token.

    Returns:
        The shared unit, or ``"mixed"`` when mixed units were allowed.

    Raises:
        MixedUnitsError: If the units differ and ``allow_mixed`` is False.
    """
    units = {spec.name: spec.normalisation.units for spec in specs}
    distinct = set(units.values())
    if len(distinct) <= 1:
        return next(iter(distinct), "log1p")
    if not allow_mixed:
        raise MixedUnitsError(
            "datasets are measured in different units and cannot be stacked as one population: "
            + ", ".join(f"{name}={unit}" for name, unit in sorted(units.items()))
            + ". Either normalise them the same way, or set training.allow_mixed_units with a "
            "dataset conditioning token so the model is told which distribution a cell is from."
        )
    return "mixed"


def sampling_weights(
    sizes: Mapping[str, int],
    scheme: str = "sqrt",
    explicit: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Each dataset's share of a training batch, summing to one.

    With 2.5M KOLF2.1J cells against the seven-line collection, ``proportional`` is effectively
    single-dataset training. ``equal`` goes the other way and oversamples the small datasets
    until the model memorises them. ``sqrt`` is the usual compromise and the default here, but
    none of the three is right by default — this is a knob to report, not to forget.

    Args:
        sizes: Cells (or experiments) per dataset.
        scheme: One of :data:`WEIGHTING_SCHEMES`.
        explicit: Required for ``explicit``; weights per dataset, normalised here.

    Returns:
        Weights per dataset, summing to 1.
    """
    if scheme not in WEIGHTING_SCHEMES:
        raise ValueError(f"unknown weighting scheme {scheme!r}; expected {WEIGHTING_SCHEMES}")
    if not sizes:
        raise ValueError("no datasets to weight")
    if any(n < 0 for n in sizes.values()):
        raise ValueError("dataset sizes cannot be negative")

    if scheme == "explicit":
        if not explicit:
            raise ValueError("scheme 'explicit' needs explicit weights per dataset")
        missing = set(sizes) - set(explicit)
        if missing:
            raise ValueError(f"no explicit weight for {sorted(missing)}")
        raw = {name: float(explicit[name]) for name in sizes}
    elif scheme == "equal":
        raw = {name: 1.0 for name in sizes}
    elif scheme == "sqrt":
        raw = {name: math.sqrt(float(n)) for name, n in sizes.items()}
    else:
        raw = {name: float(n) for name, n in sizes.items()}

    total = sum(raw.values())
    if total <= 0:
        raise ValueError("weights sum to zero; every dataset is empty or weighted out")
    return {name: value / total for name, value in raw.items()}


def merge_populations(
    populations: Mapping[str, PopulationData],
    specs: Sequence[DatasetSpec] | None = None,
    allow_mixed_units: bool = False,
) -> PopulationData:
    """Stack several datasets' populations into one, once that is allowed.

    The stacking itself is trivial — the contexts are already namespaced by dataset, so no two
    keys can collide. The two checks around it are the point:

    * The units have to agree, or mixing has to have been asked for deliberately. A z-scored
      KOLF2.1J cell and a log1p K562 cell stacked into one :class:`PopulationData` is a model
      fitting two distributions as if they were one; :func:`check_units` refuses it.
    * The feature axes have to agree, because a ``PopulationData``'s matrices are only
      comparable column by column. Load each dataset with the same ``gene_space=`` from
      :func:`geneflow.data.harmonise.build_gene_space` and they will.

    Args:
        populations: Dataset name -> its populations, as :func:`load_populations` returns.
        specs: The matching specs, for the units check. Omitted, the check is skipped — which is
            only right when the caller has already made the claim some other way.
        allow_mixed_units: Passed to :func:`check_units`.

    Returns:
        One :class:`~geneflow.models.predictor.PopulationData` over every dataset.
    """
    if not populations:
        raise ValueError("no populations to merge")
    if specs is not None:
        check_units([s for s in specs if s.name in populations], allow_mixed=allow_mixed_units)

    axes = {
        name: tuple(data.feature_names or ())
        for name, data in populations.items()
        if data.feature_names
    }
    if len(set(axes.values())) > 1:
        sizes = {name: len(axis) for name, axis in axes.items()}
        raise ValueError(
            f"datasets do not share a feature axis ({sizes}); load them with the same "
            "gene_space= so their columns mean the same genes"
        )

    control: dict[str, np.ndarray] = {}
    perturbed: dict[ExperimentKey, np.ndarray] = {}
    # The batch labels merge exactly like the matrices they describe: one entry per population,
    # keyed the same way, so stacking datasets cannot mix one dataset's batches into another's.
    # Dropping them here is what silently turned every downstream effect into a pooled difference
    # -- this function is upstream of the panel restriction and the split, both of which were also
    # dropping them, so fixing those two changed nothing until this one was fixed as well.
    control_batch: dict[str, np.ndarray] = {}
    perturbed_batch: dict[ExperimentKey, np.ndarray] = {}
    for data in populations.values():
        control.update(data.control)
        perturbed.update(data.perturbed)
        if data.control_batch:
            control_batch.update(data.control_batch)
        if data.perturbed_batch:
            perturbed_batch.update(data.perturbed_batch)
    first = next(iter(populations.values()))
    return PopulationData(
        control=control,
        perturbed=perturbed,
        feature_names=list(first.feature_names) if first.feature_names else None,
        control_batch=control_batch or None,
        perturbed_batch=perturbed_batch or None,
    )


def build_splitter(
    spec: DatasetSpec,
    perturbations: Sequence[str] | None = None,
) -> ContextHeldOutSplit | HeldOutPerturbationSplit:
    """The splitter one dataset's policy asks for.

    ``leave_one_line_out`` needs the dataset's contexts, which the spec already has.
    ``held_out_perturbation`` needs the perturbations present, which only the data knows, so
    they are passed in.
    """
    policy = spec.split
    if policy.strategy == "leave_one_line_out":
        return ContextHeldOutSplit(
            cell_lines=spec.qualified_contexts,
            n_val_lines=policy.n_val_lines,
            seed=policy.seed,
        )
    if perturbations is None:
        raise ValueError(
            f"dataset {spec.name!r} splits on held-out perturbations, so the perturbations "
            "present in the data must be passed in"
        )
    return HeldOutPerturbationSplit(
        perturbations=perturbations,
        val_fraction=policy.val_fraction,
        test_fraction=policy.test_fraction,
        seed=policy.seed,
    )


@dataclass
class JointSplit:
    """One train/val/test assignment across several datasets.

    Each dataset keeps its own split *type* — a held-out line stays a held-out line, held-out
    perturbations stay held-out perturbations — and this records which dataset the reported
    number comes from. That last part matters: a joint run that quotes one aggregate number over
    a held-out iPSC perturbation and a held-out cancer line is quoting two different claims
    added together.

    Attributes:
        per_dataset: Dataset name -> its own split spec.
        evaluation_dataset: Which dataset's held-out side the headline number comes from.
    """

    per_dataset: dict[str, SplitSpec | PerturbationSplitSpec] = field(default_factory=dict)
    evaluation_dataset: str | None = None

    def __post_init__(self) -> None:
        if self.evaluation_dataset is not None and self.evaluation_dataset not in self.per_dataset:
            raise ValueError(
                f"evaluation_dataset {self.evaluation_dataset!r} is not among the datasets "
                f"{sorted(self.per_dataset)}"
            )

    def train_contexts(self) -> list[str]:
        """Qualified contexts whose cells may be trained on."""
        out: list[str] = []
        for name, split in self.per_dataset.items():
            if isinstance(split, SplitSpec):
                out.extend(qualify(name, line) for line in split.train_lines)
            else:
                out.append(qualify(name, split.cell_line))
        return out

    def val_contexts(self) -> list[str]:
        out: list[str] = []
        for name, split in self.per_dataset.items():
            if isinstance(split, SplitSpec):
                out.extend(qualify(name, line) for line in split.val_lines)
            else:
                out.append(qualify(name, split.cell_line))
        return out

    def test_contexts(self) -> list[str]:
        """Qualified contexts that are held out as whole contexts.

        A dataset split on perturbations contributes none: its held-out side is a set of target
        genes inside a context the model does train on. :meth:`held_out_perturbations` has those.
        """
        out: list[str] = []
        for name, split in self.per_dataset.items():
            if isinstance(split, SplitSpec):
                out.extend(qualify(name, line) for line in split.test_lines)
        return out

    def held_out_perturbations(self) -> dict[str, list[str]]:
        """Target genes held out per dataset, whichever strategy put them there."""
        out: dict[str, list[str]] = {}
        for name, split in self.per_dataset.items():
            if isinstance(split, PerturbationSplitSpec):
                out[name] = list(split.test_perturbations)
            elif split.held_out_genes:
                out[name] = list(split.held_out_genes)
        return out

    def check_no_leakage(self) -> None:
        """Nothing held out as a context may also be trained on.

        Cheap, and the one failure that invalidates a whole run without crashing anything.
        """
        trained = set(self.train_contexts()) | set(self.val_contexts())
        leaked = trained & set(self.test_contexts())
        if leaked:
            raise ValueError(f"held-out contexts appear in train/val: {sorted(leaked)}")


class ConcatPerturbationDataset(Dataset):
    """Several per-dataset datasets addressed as one, each item tagged with its origin.

    Indexing is a flat concatenation; the sampling *proportions* are a sampler's job, not this
    class's, because a weighted sampler and a flat index are different concerns and conflating
    them makes the weighting invisible. See :func:`sampling_weights` and
    :meth:`weighted_sampler_weights`.

    Args:
        members: Dataset name -> a dataset yielding ``dict`` items.
        qualify_contexts: Rewrite each item's ``cell_line`` to ``dataset:cell_line``, so two
            datasets shipping the same line name stay apart.
    """

    def __init__(
        self,
        members: Mapping[str, Dataset],
        qualify_contexts: bool = True,
    ) -> None:
        if not members:
            raise ValueError("ConcatPerturbationDataset needs at least one member dataset")
        self.names = list(members)
        self.members = dict(members)
        self.qualify_contexts = qualify_contexts

        self._sizes = [len(self.members[name]) for name in self.names]
        if any(size == 0 for size in self._sizes):
            empty = [name for name, size in zip(self.names, self._sizes, strict=True) if size == 0]
            raise ValueError(f"member datasets are empty: {sorted(empty)}")
        self._offsets: list[int] = []
        running = 0
        for size in self._sizes:
            running += size
            self._offsets.append(running)

    @property
    def sizes(self) -> dict[str, int]:
        return dict(zip(self.names, self._sizes, strict=True))

    def __len__(self) -> int:
        return self._offsets[-1]

    def locate(self, index: int) -> tuple[str, int]:
        """Which member dataset a flat index falls in, and where."""
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(f"index {index} out of range for {len(self)} items")
        member = bisect.bisect_right(self._offsets, index)
        start = self._offsets[member - 1] if member else 0
        return self.names[member], index - start

    def __getitem__(self, index: int) -> dict[str, object]:
        name, local = self.locate(index)
        item = dict(self.members[name][local])
        item["dataset"] = name
        if self.qualify_contexts and "cell_line" in item:
            item["cell_line"] = qualify(name, str(item["cell_line"]))
        return item

    def weighted_sampler_weights(
        self,
        scheme: str = "sqrt",
        explicit: Mapping[str, float] | None = None,
    ) -> np.ndarray:
        """Per-item weights for ``torch.utils.data.WeightedRandomSampler``.

        A dataset's share of each batch is :func:`sampling_weights`; every item inside it is
        equally likely, so an item's weight is that share divided by the dataset's size.
        """
        shares = sampling_weights(self.sizes, scheme=scheme, explicit=explicit)
        weights = np.empty(len(self), dtype=np.float64)
        start = 0
        for name, size in zip(self.names, self._sizes, strict=True):
            weights[start : start + size] = shares[name] / size
            start += size
        return weights
