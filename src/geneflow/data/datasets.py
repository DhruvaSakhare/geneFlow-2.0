"""Datasets over CRISPRi Perturb-seq experiments.

The unit of training is a *(context, target gene)* pair: a population of control cells from one
cell line, and a population of cells in which one gene was knocked down in that same line. The
model never sees a one-to-one pairing of cells, only the two populations, which is exactly what
flow matching needs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.utils.data import Dataset

from geneflow.models.predictor import CONTROL_LABEL, ExperimentKey, PopulationData

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData


@dataclass
class PerturbationBatch:
    """One training batch.

    Attributes:
        z_control: Latent control cells, shape ``(batch, latent_dim)``.
        z_perturbed: Latent perturbed cells, shape ``(batch, latent_dim)``. Drawn independently
            from the perturbed population — row ``i`` is not the same cell as ``z_control[i]``.
        cell_line: Cell line identifier for each row, length ``batch``.
        target_gene: Knocked-down gene symbol for each row, length ``batch``.
    """

    z_control: torch.Tensor
    z_perturbed: torch.Tensor
    cell_line: list[str]
    target_gene: list[str]

    def to(self, device: torch.device | str) -> PerturbationBatch:
        """Move tensors to ``device``, leaving the metadata untouched."""
        return PerturbationBatch(
            z_control=self.z_control.to(device),
            z_perturbed=self.z_perturbed.to(device),
            cell_line=self.cell_line,
            target_gene=self.target_gene,
        )

    def __len__(self) -> int:
        return self.z_control.shape[0]


class PerturbSeqDataset(Dataset):
    """Samples ``(control cell, perturbed cell)`` pairs from a set of perturbation experiments.

    Each item draws one control cell and one perturbed cell at random from the same
    ``(cell_line, target_gene)`` experiment. The pairing is arbitrary by design: flow matching
    only needs samples from the two marginals.

    Args:
        latents: Encoded cells, shape ``(n_cells, latent_dim)``.
        cell_line: Cell line of each cell, length ``n_cells``.
        target_gene: Knocked-down gene of each cell, length ``n_cells``. Control cells carry
            ``control_label``.
        control_label: The value in ``target_gene`` that marks a non-targeting / control cell.
        batch: Optional sequencing batch of each cell, length ``n_cells``. When given, a perturbed
            cell is paired with a control cell **from its own batch**, so that depth and day
            differences cancel in the subtraction the way line differences already do. Without it
            the control pool is the whole cell line, which on these datasets means averaging over
            as many as 56 batches: any systematic difference between a control batch and a
            perturbed batch then enters the predicted effect as biology. Every context we have
            does carry controls in every batch, so matching costs no data; four of five datasets
            simply never declared the column.
        rng: Optional seeded generator, for reproducible pairing.

    Attributes:
        unmatched: Count of items served from the line-wide pool because their own batch had no
            control cells. Zero on our datasets; non-zero means the fallback fired and the effect
            for those cells is batch-confounded again, so it is reported rather than hidden.
    """

    def __init__(
        self,
        latents: np.ndarray | torch.Tensor,
        cell_line: list[str],
        target_gene: list[str],
        control_label: str = "non-targeting",
        batch: list[str] | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.latents = _as_float32(latents)
        if self.latents.ndim != 2:
            raise ValueError(f"latents must be 2-D (n_cells, latent_dim), got {self.latents.shape}")
        self.cell_line = [str(line) for line in cell_line]
        self.target_gene = [str(gene) for gene in target_gene]
        if not len(self.cell_line) == len(self.target_gene) == self.latents.shape[0]:
            raise ValueError(
                f"{self.latents.shape[0]} latent rows, {len(self.cell_line)} cell lines and "
                f"{len(self.target_gene)} target genes; one of each is needed per cell"
            )
        self.control_label = str(control_label)
        self.batch = [str(b) for b in batch] if batch is not None else None
        if self.batch is not None and len(self.batch) != self.latents.shape[0]:
            raise ValueError(
                f"{self.latents.shape[0]} latent rows but {len(self.batch)} batch labels; "
                "a partial batch column would silently match some cells and pool the rest"
            )
        self.unmatched = 0
        self.rng = rng if rng is not None else np.random.default_rng()

        control: dict[str, list[int]] = {}
        perturbed: dict[tuple[str, str], list[int]] = {}
        for row, (line, gene) in enumerate(zip(self.cell_line, self.target_gene, strict=True)):
            if gene == self.control_label:
                control.setdefault(line, []).append(row)
            else:
                perturbed.setdefault((line, gene), []).append(row)

        # Controls indexed by (line, batch) as well as by line, so a pair can be matched within a
        # batch and fall back to the line only where that batch has no controls.
        control_by_batch: dict[tuple[str, str], list[int]] = {}
        if self.batch is not None:
            for row, (line, gene) in enumerate(
                zip(self.cell_line, self.target_gene, strict=True)
            ):
                if gene == self.control_label:
                    control_by_batch.setdefault((line, self.batch[row]), []).append(row)
        self._control_rows_by_batch = {
            key: np.asarray(rows, dtype=np.int64) for key, rows in control_by_batch.items()
        }

        # An experiment without controls in its own context cannot be a training pair: the flow
        # transports *from* that context's unperturbed population, and there is nothing to
        # transport from. Refused here rather than silently paired with another line's controls,
        # which would train the model to cross contexts and call it a perturbation effect.
        orphaned = sorted({line for line, _ in perturbed if line not in control})
        if orphaned:
            raise ValueError(
                f"cell line(s) {orphaned} have perturbed cells but no cells labelled "
                f"{self.control_label!r}; check control_label against the data, since a "
                "perturbation has no effect without its own context's controls"
            )

        self._control_rows = {
            line: np.asarray(rows, dtype=np.int64) for line, rows in control.items()
        }
        self._experiments = sorted(perturbed)
        self._perturbed_rows = {
            key: np.asarray(perturbed[key], dtype=np.int64) for key in self._experiments
        }
        # One item per perturbed cell, grouped by experiment, so an epoch covers the perturbed
        # marginal exactly once; the control partner is resampled instead. Both marginals are
        # what flow matching needs, and resampling the cheaper side keeps the coverage of the
        # scarcer one deterministic.
        self._experiment_of = np.concatenate(
            [np.full(len(self._perturbed_rows[key]), i, dtype=np.int64)
             for i, key in enumerate(self._experiments)]
        ) if self._experiments else np.zeros(0, dtype=np.int64)
        self._rows = np.concatenate(
            [self._perturbed_rows[key] for key in self._experiments]
        ) if self._experiments else np.zeros(0, dtype=np.int64)

    @property
    def latent_dim(self) -> int:
        return int(self.latents.shape[1])

    @classmethod
    def from_anndata(
        cls,
        adata: AnnData,
        latent_key: str = "X_uce",
        cell_line_key: str = "cell_line",
        target_gene_key: str = "target_gene",
        control_label: str = "non-targeting",
        rng: np.random.Generator | None = None,
    ) -> PerturbSeqDataset:
        """Build a dataset from an :class:`anndata.AnnData` whose ``obsm[latent_key]`` holds
        pre-encoded cells and whose ``obs`` carries the cell line and target gene."""
        if latent_key not in adata.obsm:
            raise KeyError(
                f"obsm has no {latent_key!r}; encode the cells first (`geneflow encode`) — "
                f"obsm has {sorted(adata.obsm)}"
            )
        for key in (cell_line_key, target_gene_key):
            if key not in adata.obs.columns:
                raise KeyError(f"obs has no column {key!r}; it has {sorted(adata.obs.columns)}")
        return cls(
            latents=np.asarray(adata.obsm[latent_key]),
            cell_line=[str(v) for v in adata.obs[cell_line_key]],
            target_gene=[str(v) for v in adata.obs[target_gene_key]],
            control_label=control_label,
            rng=rng,
        )

    @classmethod
    def from_population(
        cls,
        population: PopulationData,
        control_label: str = CONTROL_LABEL,
        rng: np.random.Generator | None = None,
    ) -> PerturbSeqDataset:
        """Flatten a :class:`~geneflow.models.predictor.PopulationData` of *latents* into items.

        This is the seam between the loader and the training loop: everything upstream speaks
        ``PopulationData`` (one control matrix per context, one perturbed matrix per experiment)
        and everything downstream wants pairs. The population must already be encoded — the rows
        become latent vectors verbatim.
        """
        blocks: list[np.ndarray] = []
        lines: list[str] = []
        genes: list[str] = []
        for line in sorted(population.control):
            matrix = population.control[line]
            if matrix.shape[0] == 0:
                continue
            blocks.append(np.asarray(matrix, dtype=np.float32))
            lines += [line] * matrix.shape[0]
            genes += [control_label] * matrix.shape[0]
        for key in population.experiments:
            matrix = population.perturbed[key]
            if matrix.shape[0] == 0:
                continue
            blocks.append(np.asarray(matrix, dtype=np.float32))
            lines += [key.cell_line] * matrix.shape[0]
            genes += [key.target_gene] * matrix.shape[0]

        width = population.n_features if blocks else 0
        latents = np.vstack(blocks) if blocks else np.zeros((0, width), dtype=np.float32)
        return cls(
            latents=latents,
            cell_line=lines,
            target_gene=genes,
            control_label=control_label,
            rng=rng,
        )

    @property
    def experiments(self) -> list[tuple[str, str]]:
        """The ``(cell_line, target_gene)`` pairs covered by this dataset."""
        return list(self._experiments)

    @property
    def experiment_keys(self) -> list[ExperimentKey]:
        """The same experiments as :class:`~geneflow.models.predictor.ExperimentKey` objects."""
        return [ExperimentKey(line, gene) for line, gene in self._experiments]

    @property
    def cell_lines(self) -> list[str]:
        """Contexts with control cells, which is every context this dataset can draw from."""
        return sorted(self._control_rows)

    def control_latents(self) -> dict[str, np.ndarray]:
        """``{cell_line: (n_control_cells, latent_dim)}`` for this side of the split.

        The conditioning assembler's cell-line context layer is fitted from exactly this: a
        context is described to the model by its own unperturbed population. Taking it from the
        dataset rather than re-deriving it is what keeps the fit on the training side — a held-out
        context never appears in a training dataset, so it cannot leak in here, and it arrives at
        prediction time as a masked token of the right width instead.
        """
        return {
            line: _as_float32(self.latents[rows]) for line, rows in self._control_rows.items()
        }

    def n_control_cells(self, cell_line: str) -> int:
        return int(len(self._control_rows.get(cell_line, ())))

    def n_perturbed_cells(self, cell_line: str, target_gene: str) -> int:
        return int(len(self._perturbed_rows.get((cell_line, target_gene), ())))

    def __len__(self) -> int:
        return int(len(self._rows))

    def __getitem__(self, index: int) -> dict[str, object]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(f"index {index} out of range for {len(self)} items")
        line, gene = self._experiments[int(self._experiment_of[index])]
        perturbed_row = int(self._rows[index])
        controls = self._control_rows[line]
        if self.batch is not None:
            same_batch = self._control_rows_by_batch.get((line, self.batch[perturbed_row]))
            if same_batch is not None and len(same_batch):
                controls = same_batch
            else:
                # Counted, not silently pooled: this cell's effect is batch-confounded again.
                self.unmatched += 1
        control_row = int(controls[self.rng.integers(len(controls))])
        return {
            "z_control": self.latents[control_row],
            "z_perturbed": self.latents[perturbed_row],
            "cell_line": line,
            "target_gene": gene,
        }


def collate_perturbations(items: Sequence[dict[str, object]]) -> PerturbationBatch:
    """Collate dataset items into a :class:`PerturbationBatch`.

    Extra keys an item may carry (``dataset``, from
    :class:`~geneflow.data.multi.ConcatPerturbationDataset`) are dropped: the trainer reads the
    four fields below and nothing else.
    """
    if not items:
        raise ValueError("cannot collate an empty batch")
    return PerturbationBatch(
        z_control=torch.as_tensor(
            np.stack([np.asarray(item["z_control"], dtype=np.float32) for item in items]),
            dtype=torch.float32,
        ),
        z_perturbed=torch.as_tensor(
            np.stack([np.asarray(item["z_perturbed"], dtype=np.float32) for item in items]),
            dtype=torch.float32,
        ),
        cell_line=[str(item["cell_line"]) for item in items],
        target_gene=[str(item["target_gene"]) for item in items],
    )


def _as_float32(values: np.ndarray | torch.Tensor) -> np.ndarray:
    """Latents as a float32 array, whichever framework produced them."""
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy().astype(np.float32, copy=False)
    return np.asarray(values, dtype=np.float32)
