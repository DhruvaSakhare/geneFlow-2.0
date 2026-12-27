"""The interface every perturbation model answers to, geneFlow and the baselines alike.

A model here does one thing: given a population of control cells from some cellular context and
the name of a gene to knock down, produce the population those cells would have become. That is
the whole contract, and it is deliberately narrow enough that a one-line baseline can satisfy it
as honestly as the flow matching model can.

Keeping the baselines behind the same interface is not tidiness. A baseline that runs through a
separate script, with its own splits and its own output format, is the usual way a reported
"geneFlow beats the control mean" turns out to be an artefact of two different evaluations. Here
the only thing that differs between a baseline run and a geneFlow run is which
:class:`PerturbationPredictor` is constructed: same :class:`PopulationData`, same requests, same
:mod:`geneflow.evaluation.predictions` assembly, same cell-eval2 invocation.

Everything is plain ``numpy`` in whatever space the caller chose — expression, or a latent space.
The baselines work in expression space by default, because they need no encoder and handing the
floor an encoder's reconstruction error would flatter the model above it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    import torch

    from geneflow.conditioning.tokens import ConditioningTokens
    from geneflow.models.sampler import FlowSampler

#: The label marking non-targeting cells, matching cell-eval2's own default.
CONTROL_LABEL = "non-targeting"


@dataclass(frozen=True)
class ExperimentKey:
    """One ``(cell line, target gene)`` experiment — the unit everything is keyed by."""

    cell_line: str
    target_gene: str

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.cell_line}/{self.target_gene}"


@dataclass
class PopulationData:
    """Observed cell populations, which is all any of these models is given.

    Attributes:
        control: ``{cell_line: (n_cells, n_features)}``. Every cell line that appears in
            ``perturbed`` needs one: an effect is only defined against its own context's control.
        perturbed: ``{ExperimentKey: (n_cells, n_features)}``.
        feature_names: Gene symbols, or latent dimension names, length ``n_features``. Carried
            through to the prediction file so a misalignment is caught rather than scored.
        control_batch: Optional ``{cell_line: (n_cells,)}`` sequencing batch of each control cell.
        perturbed_batch: Optional ``{ExperimentKey: (n_cells,)}`` batch of each perturbed cell.
            Given both, :meth:`mean_effect` computes the effect **within each batch and averages
            the results**, instead of differencing against a control mean pooled over every batch.
            That matters because the effect vector is these models' training target: with pooled
            controls, a perturbed population from one batch is differenced against an average over
            as many as 56, so any depth or day offset between them enters the target as biology and
            the model learns to predict batch offsets. Averaging within-batch differences is the
            standard fixed-effects treatment -- the offset cancels inside each term rather than
            being averaged over afterwards.
    """

    control: dict[str, np.ndarray]
    perturbed: dict[ExperimentKey, np.ndarray] = field(default_factory=dict)
    feature_names: list[str] | None = None
    control_batch: dict[str, np.ndarray] | None = None
    perturbed_batch: dict[ExperimentKey, np.ndarray] | None = None

    def __post_init__(self) -> None:
        widths = {array.shape[1] for array in self.control.values()}
        widths |= {array.shape[1] for array in self.perturbed.values()}
        if len(widths) > 1:
            raise ValueError(f"populations disagree on feature count: {sorted(widths)}")
        if self.feature_names is not None and widths and len(self.feature_names) != next(
            iter(widths)
        ):
            raise ValueError(
                f"{len(self.feature_names)} feature names but {next(iter(widths))} columns"
            )
        missing = sorted(
            {key.cell_line for key in self.perturbed} - set(self.control)
        )
        if missing:
            raise ValueError(f"no control population for cell line(s) {missing}")

    @property
    def n_features(self) -> int:
        for array in (*self.control.values(), *self.perturbed.values()):
            return int(array.shape[1])
        raise ValueError("empty PopulationData has no feature count")

    @property
    def experiments(self) -> list[ExperimentKey]:
        return sorted(self.perturbed, key=lambda k: (k.cell_line, k.target_gene))

    @property
    def cell_lines(self) -> list[str]:
        return sorted(self.control)

    @property
    def target_genes(self) -> list[str]:
        return sorted({key.target_gene for key in self.perturbed})

    def mean_effect(self, key: ExperimentKey) -> np.ndarray:
        """Mean perturbed profile minus the mean control profile of the *same* cell line.

        Subtracting the matching control is what makes effects comparable across lines at all;
        the baseline expression of a line otherwise dominates every distance.
        """
        if key not in self.perturbed:
            raise KeyError(f"no perturbed population for {key}")
        per_batch = self.effect_per_batch(key)
        if per_batch is not None:
            return np.asarray(np.mean(per_batch, axis=0), dtype=np.float64)
        perturbed = self.perturbed[key].mean(axis=0)
        control = self.control[key.cell_line].mean(axis=0)
        return np.asarray(perturbed - control, dtype=np.float64)

    def effect_per_batch(self, key: ExperimentKey) -> np.ndarray | None:
        """One effect per batch that holds both perturbed cells and controls.

        Returns ``None`` when no batch labels were given, so callers fall back to the pooled
        difference rather than silently getting a different quantity.

        A batch with perturbed cells but no controls is skipped: there is nothing to difference it
        against, and folding it into a pooled control mean is exactly the confound this avoids.
        Every context we have does carry controls in every batch, so in practice nothing is
        dropped -- but if that ever stops being true, the effect is computed from fewer batches
        rather than from the wrong controls.
        """
        if self.control_batch is None or self.perturbed_batch is None:
            return None
        labels = self.perturbed_batch.get(key)
        control_labels = self.control_batch.get(key.cell_line)
        if labels is None or control_labels is None:
            return None

        perturbed = self.perturbed[key]
        controls = self.control[key.cell_line]
        rows: list[np.ndarray] = []
        for label in np.unique(labels):
            control_rows = controls[control_labels == label]
            if not len(control_rows):
                continue
            rows.append(
                perturbed[labels == label].mean(axis=0) - control_rows.mean(axis=0)
            )
        if not rows:
            return None
        return np.asarray(rows, dtype=np.float64)

    def effect_reliability(self, key: ExperimentKey) -> float | None:
        """How well this perturbation's effect replicates across batches.

        The mean across genes of the per-batch standard deviation, divided by the magnitude of the
        mean effect: small means the batches agree about what the knockdown did, large means the
        effect is mostly noise. ``None`` without batch labels, or from a single batch, where the
        question cannot be asked.

        This is a by-product of computing effects within batches, and it is the quantity worth
        keying conservative DE calling off: a gene whose effect replicates is one whose
        differential expression can be trusted, and our own null calibration already says most
        called genes are not that.
        """
        per_batch = self.effect_per_batch(key)
        if per_batch is None or len(per_batch) < 2:
            return None
        magnitude = float(np.abs(per_batch.mean(axis=0)).mean())
        if magnitude == 0.0:
            return float("inf")
        return float(per_batch.std(axis=0).mean() / magnitude)

    def effects(self) -> dict[ExperimentKey, np.ndarray]:
        """Mean effect of every experiment."""
        return {key: self.mean_effect(key) for key in self.experiments}

    def effects_by_gene(self) -> dict[str, list[np.ndarray]]:
        """``{target_gene: [effect in each cell line that measured it]}``."""
        grouped: dict[str, list[np.ndarray]] = {}
        for key, effect in self.effects().items():
            grouped.setdefault(key.target_gene, []).append(effect)
        return grouped

    def subset(
        self,
        cell_lines: Iterable[str] | None = None,
        target_genes: Iterable[str] | None = None,
        exclude_cell_lines: Iterable[str] | None = None,
        exclude_target_genes: Iterable[str] | None = None,
    ) -> PopulationData:
        """A view holding only the named lines and genes.

        This is how a split is applied: the same :class:`PopulationData` is narrowed to the
        training side for ``fit`` and to the held-out side for the requests, so a baseline cannot
        quietly see a test context that geneFlow was kept away from.
        """
        keep_lines = set(cell_lines) if cell_lines is not None else set(self.control)
        keep_lines -= set(exclude_cell_lines or ())
        keep_genes = (
            set(target_genes)
            if target_genes is not None
            else {key.target_gene for key in self.perturbed}
        )
        keep_genes -= set(exclude_target_genes or ())
        return PopulationData(
            control={line: array for line, array in self.control.items() if line in keep_lines},
            perturbed={
                key: array
                for key, array in self.perturbed.items()
                if key.cell_line in keep_lines and key.target_gene in keep_genes
            },
            feature_names=list(self.feature_names) if self.feature_names else None,
        )


@dataclass
class PredictionRequest:
    """Predict the response of one context's controls to one knockdown.

    Attributes:
        cell_line: The context being predicted, which may be one no model has seen.
        target_gene: The gene knocked down.
        control: That context's control cells, shape ``(n_cells, n_features)``. Supplied rather
            than looked up, because at prediction time the controls are the only thing available
            for a held-out line.
        n_cells: How many cells to return; ``None`` returns one per control cell. cell-eval2
            skips cell-level checks below 50 cells per perturbation, so keep it above that.
    """

    cell_line: str
    target_gene: str
    control: np.ndarray
    n_cells: int | None = None

    @property
    def key(self) -> ExperimentKey:
        return ExperimentKey(self.cell_line, self.target_gene)

    @property
    def size(self) -> int:
        return int(self.n_cells if self.n_cells is not None else self.control.shape[0])


def resample(cells: np.ndarray, n_cells: int, rng: np.random.Generator) -> np.ndarray:
    """Take ``n_cells`` rows from ``cells``: all of them, a subset, or a bootstrap."""
    have = cells.shape[0]
    if have == 0:
        raise ValueError("cannot resample an empty population")
    if n_cells == have:
        return np.asarray(cells, dtype=np.float32)
    replace = n_cells > have
    index = rng.choice(have, size=n_cells, replace=replace)
    return np.asarray(cells[index], dtype=np.float32)


class PerturbationPredictor(ABC):
    """Fit on observed populations, then predict a population per request.

    Subclasses are geneFlow (:class:`GeneFlowPredictor`) and the baselines in
    :mod:`geneflow.baselines`. ``fit`` must only ever be handed the training side of a split.
    """

    #: Short name, used in configs, logs and the results table.
    name: str

    @abstractmethod
    def fit(self, data: PopulationData) -> PerturbationPredictor:
        """Learn whatever this model learns from the training populations. Returns ``self``."""

    @abstractmethod
    def predict(self, request: PredictionRequest) -> np.ndarray:
        """Predicted perturbed cells, shape ``(request.size, n_features)``."""

    def predict_many(self, requests: Sequence[PredictionRequest]) -> list[np.ndarray]:
        """Predict a batch of requests, in order."""
        return [self.predict(request) for request in requests]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(name={self.name!r})"


class GeneFlowPredictor(PerturbationPredictor):
    """geneFlow behind the same interface as the baselines.

    Thin on purpose: the model is already trained by :mod:`geneflow.training.trainer`, so this
    only encodes the controls, integrates the field, and decodes. ``fit`` is a no-op — the
    training split has already done its work — which is why the baselines' ``fit`` is the only
    place a split can leak.

    Args:
        sampler: A :class:`~geneflow.models.sampler.FlowSampler` over the trained field.
        conditioning: ``(cell_line, target_gene) -> cond``, giving whatever the field takes:
            :class:`~geneflow.conditioning.tokens.ConditioningTokens` for the cross-attention
            field, a ``(1, cond_dim)`` tensor for the FiLM one.
        encode: Expression to latent. Identity when the caller already works in latent space.
        decode: Latent back to expression. Identity likewise.
        seed: Seed for resampling when a request asks for a different number of cells.
    """

    name = "geneflow"

    def __init__(
        self,
        sampler: FlowSampler,
        conditioning: Callable[[str, str], torch.Tensor | ConditioningTokens],
        encode: Callable[[np.ndarray], torch.Tensor] | None = None,
        decode: Callable[[torch.Tensor], np.ndarray] | None = None,
        seed: int = 0,
    ) -> None:
        self.sampler = sampler
        self.conditioning = conditioning
        self.encode = encode
        self.decode = decode
        self.rng = np.random.default_rng(seed)

    def fit(self, data: PopulationData) -> GeneFlowPredictor:
        """No-op: the field was trained by the trainer, not here."""
        return self

    def predict(self, request: PredictionRequest) -> np.ndarray:
        import torch

        controls = resample(request.control, request.size, self.rng)
        if self.encode is not None:
            latents = self.encode(controls)
        else:
            latents = torch.as_tensor(controls, dtype=torch.float32)
        predicted = self.sampler.sample(
            latents, self.conditioning(request.cell_line, request.target_gene)
        )
        if self.decode is not None:
            return np.asarray(self.decode(predicted), dtype=np.float32)
        return predicted.detach().cpu().numpy().astype(np.float32)


def pooled_effect(
    effects: Mapping[str, list[np.ndarray]],
    gene: str,
    pool: str = "mean",
) -> np.ndarray | None:
    """Pool one gene's effects across the cell lines that measured it.

    Args:
        effects: As returned by :meth:`PopulationData.effects_by_gene`.
        gene: The target gene.
        pool: ``"mean"`` or ``"median"``. The median is the safer default when a gene was
            measured in only a few lines and one of them misbehaved, but it throws away the
            magnitude agreement that the mean keeps.

    Returns:
        The pooled effect, or ``None`` if the gene was never measured.
    """
    if pool not in {"mean", "median"}:
        raise ValueError(f"unknown pool {pool!r}; expected 'mean' or 'median'")
    observed = effects.get(gene)
    if not observed:
        return None
    stacked = np.stack(observed)
    return stacked.mean(axis=0) if pool == "mean" else np.median(stacked, axis=0)
