"""Read a panel of genes out of a COLUMN-sparse h5ad, keeping cells rather than collapsing them.

WHY THIS EXISTS, and it is the answer to "why so few cells?" rather than a new feature.

Every cell cap in this project traces back to one assumption: that an h5ad is read a chunk of
CELLS at a time. The loader materialises `chunk_size` rows at the file's FULL gene width before
the panel is applied, so 5,000 rows of a 37,567-gene file is 1.5 GB of transient per chunk, and
holding a few hundred cells for each of eleven thousand perturbations is tens of gigabytes. Caps
were the way out, and they cost cells: at a 50-cell cap a technical duplicate has 25 cells a
half, which is where "KOLF2.1J is not measurable" came from.

**The KOLF2.1J atlas is stored `csc_matrix` — column-sparse.** Measured on the file: shape
(2,659,209, 37,567), 7.87e9 stored values, a median of 11,274 per column and 712,818 at the 90th
percentile. A row-chunked read of a CSC matrix is the pathological access pattern — every chunk
touches every column — while reading one GENE is a single contiguous slice. Timed on the login
node, twenty columns and eight million values came back in 0.2 s, about 40M values a second, so a
4,000-gene panel is a minute or two of I/O **for all 2.66M cells**.

So on this file a per-perturbation cell cap is not buying memory. It is paying for the wrong
access pattern. Read the panel's columns instead and the cap can be dropped: what is held is
(cells kept) x (panel genes), and the cells kept are chosen before any expression is read.

What this module does, in ONE pass over the panel's columns:

* keeps the CELLS of the perturbations named in ``keep_cells_for``, plus the controls — the only
  places a distributional metric needs a population;
* accumulates a streaming MEAN for every other perturbation, which is Dhruva's own point about
  pseudobulk: the closed-form arms only ever see one mean per perturbation, so collapsing while
  reading makes the training side cost (perturbations x genes) instead of (cells x genes).

NORMALISATION USES THE CELL'S STORED TOTAL, NOT THE PANEL'S SUM, and that distinction decides
whether the numbers mean anything. Normalising to 1e4 requires each cell's total counts over ALL
37,567 genes; the panel holds a few thousand. Summing the panel instead would scale every cell by
a different, panel-dependent number and quietly rewrite the units. ``obs/total_counts`` is the
file's own total and is what is used; :func:`check_totals` asserts the panel's sum never exceeds
it, which a wrong column would fail.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence

import h5py
import numpy as np

from geneflow.utils.logging import get_logger

logger = get_logger("cell_panel")

__all__ = [
    "CellPanel",
    "categorical_column",
    "check_totals",
    "choose_rows",
    "read_cell_panel",
]


def categorical_column(group: h5py.Group, name: str) -> np.ndarray:
    """One obs or var column as strings, categorical or plain.

    The same job as ``scripts/build_effects.py::_categorical``, which is where this convention was
    worked out; the two should converge on this one, but that script is being edited on other
    branches and a merge conflict there is worse than a duplicate here. The legacy
    ``__categories`` layout that the GSE264667 pair uses is handled there and NOT here, because
    nothing read through this module stores its columns that way — a file that does raises below
    rather than being read as integers.
    """
    node = group[name]
    if isinstance(node, h5py.Group):
        if "categories" not in node or "codes" not in node:
            raise SystemExit(
                f"obs/{name} is a group holding {sorted(node)}, which this reader does not know. "
                "The legacy __categories layout is handled in scripts/build_effects.py."
            )
        categories = np.asarray(
            [c.decode() if isinstance(c, bytes) else str(c) for c in node["categories"][:]]
        )
        codes = np.asarray(node["codes"][:])
        if codes.size and codes.max() >= categories.size:
            raise SystemExit(
                f"obs/{name}: code {int(codes.max())} past {categories.size} category names"
            )
        return categories[codes]
    values = np.asarray(node[:])
    if values.dtype.kind in "SO":
        return np.asarray([v.decode() if isinstance(v, bytes) else str(v) for v in values])
    return values.astype(str)


@dataclasses.dataclass
class CellPanel:
    """Cells for some perturbations, means for the rest, over one gene panel."""

    genes: list[str]
    cells: np.ndarray
    """``(n_kept, n_genes)`` normalised expression for the kept cells."""
    cell_target: np.ndarray
    """``(n_kept,)`` target gene of each kept cell; the control label for controls."""
    cell_batch: np.ndarray
    """``(n_kept,)`` batch label of each kept cell."""
    means: dict[str, np.ndarray]
    """Mean profile per perturbation whose cells were NOT kept."""
    mean_counts: dict[str, int]
    """How many cells stand behind each of those means."""
    control_label: str

    @property
    def control_cells(self) -> np.ndarray:
        return self.cells[self.cell_target == self.control_label]

    def population(self, gene: str) -> np.ndarray:
        return self.cells[self.cell_target == gene]

    def kept_genes(self) -> list[str]:
        """The perturbations whose cells were kept, controls excluded."""
        return sorted(set(self.cell_target.tolist()) - {self.control_label})


def choose_rows(
    targets: np.ndarray,
    keep_cells_for: Iterable[str],
    control_label: str,
    max_cells_per_group: int | None = None,
    max_control_cells: int | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Which rows to keep cells for, decided before any expression is read.

    Both caps default to ``None``, meaning every cell. That is the point of the module and it is a
    deliberate default rather than an oversight: on a column-sparse file the cost of a cell is its
    panel width, so a cap has to justify itself against a memory figure rather than being carried
    over from the row-chunked path. Where one is passed, the rows are a RANDOM sample rather than
    the first n — the atlas is ordered by channel, so taking the first n cells of a perturbation
    takes the channels it happened to be sequenced in first, which is a batch confound rather than
    a thinning.
    """
    rng = np.random.default_rng(seed)
    wanted: list[np.ndarray] = []
    for gene in sorted(set(keep_cells_for)):
        rows = np.flatnonzero(targets == gene)
        if max_cells_per_group is not None and rows.size > max_cells_per_group:
            rows = np.sort(rng.choice(rows, size=max_cells_per_group, replace=False))
        wanted.append(rows)
    controls = np.flatnonzero(targets == control_label)
    if max_control_cells is not None and controls.size > max_control_cells:
        controls = np.sort(rng.choice(controls, size=max_control_cells, replace=False))
    wanted.append(controls)
    return np.sort(np.concatenate(wanted)) if wanted else np.array([], dtype=np.int64)


def check_totals(panel_sum: np.ndarray, totals: np.ndarray, tolerance: float = 1e-3) -> None:
    """A panel's per-cell sum must not exceed that cell's stored total.

    The one check available without reading all 37,567 columns, and it is enough to catch the
    fault that matters: a ``total_counts`` column that is not this matrix's totals (a different
    layer, a different normalisation, a stale copy) would make the normalisation silently wrong in
    a way no downstream number could reveal. A panel sum ABOVE the total is impossible if the
    column is right, so any excess beyond rounding stops the run.
    """
    if panel_sum.shape != totals.shape:
        raise ValueError(f"{panel_sum.shape} panel sums against {totals.shape} totals")
    if (totals <= 0).any():
        raise SystemExit(
            f"{int((totals <= 0).sum())} cells have a stored total of zero or less, so they "
            "cannot be normalised. Filter them before reading."
        )
    excess = panel_sum - totals
    worst = float(excess.max()) if excess.size else 0.0
    if worst > tolerance * float(totals.max()):
        raise SystemExit(
            f"the panel's counts exceed the stored total by up to {worst:.3f} on some cell, so "
            "obs/total_counts is not this matrix's row sum and normalising by it would be wrong"
        )


def read_cell_panel(
    path: str,
    panel: Sequence[str],
    *,
    target_key: str,
    batch_key: str,
    var_key: str,
    control_label: str,
    keep_cells_for: Iterable[str],
    mean_targets: Iterable[str] | None = None,
    total_counts_key: str = "total_counts",
    target_sum: float = 1e4,
    log1p: bool = True,
    max_cells_per_group: int | None = None,
    max_control_cells: int | None = None,
    seed: int = 0,
) -> CellPanel:
    """Read ``panel`` out of a CSC h5ad: cells for some targets, means for the rest.

    ``mean_targets`` defaults to every perturbation in the file that is not in
    ``keep_cells_for``, which is what makes the training side use every cell there is.
    """
    handle = h5py.File(path, "r")
    matrix = handle["X"]
    encoding = matrix.attrs.get("encoding-type")
    if encoding != "csc_matrix":
        raise SystemExit(
            f"X is {encoding!r}, not csc_matrix. This reader slices COLUMNS, which is only the "
            "cheap access pattern on a column-sparse matrix; use the chunked row loader instead."
        )
    n_cells, n_all_genes = (int(v) for v in matrix.attrs["shape"])

    var_names = categorical_column(handle["var"], var_key)
    position = {gene: row for row, gene in enumerate(var_names)}
    genes = [gene for gene in panel if gene in position]
    if not genes:
        raise SystemExit(f"none of the panel's {len(panel)} genes are in var/{var_key}")
    if len(genes) < len(panel):
        logger.info("panel: %d of %d genes are in this file", len(genes), len(panel))

    targets = categorical_column(handle["obs"], target_key)
    batches = categorical_column(handle["obs"], batch_key)
    if targets.shape[0] != n_cells:
        raise SystemExit(f"obs/{target_key} covers {targets.shape[0]} of {n_cells} cells")

    keep_cells_for = sorted(set(keep_cells_for))
    rows = choose_rows(
        targets,
        keep_cells_for,
        control_label,
        max_cells_per_group=max_cells_per_group,
        max_control_cells=max_control_cells,
        seed=seed,
    )
    if rows.size == 0:
        raise SystemExit("no cells selected; check the target names and the control label")

    # Row -> position in the kept block, as a dense lookup over all cells. 2.66M int64 is 21 MB
    # and turns the per-column filter into two array operations instead of a search.
    slot = np.full(n_cells, -1, dtype=np.int64)
    slot[rows] = np.arange(rows.size)

    if mean_targets is None:
        mean_targets = sorted(set(targets.tolist()) - set(keep_cells_for) - {control_label})
    else:
        mean_targets = sorted(set(mean_targets) - {control_label})
    mean_index = {gene: i for i, gene in enumerate(mean_targets)}
    # Each cell's row in the mean accumulator, -1 where it contributes to no mean.
    mean_slot = np.array(
        [mean_index.get(target, -1) for target in targets], dtype=np.int64
    )
    mean_counts = np.bincount(
        mean_slot[mean_slot >= 0], minlength=len(mean_targets)
    ).astype(np.int64)

    logger.info(
        "keeping %d cells over %d panel genes (%d perturbations with cells, %d controls), "
        "and streaming means for %d more perturbations",
        rows.size,
        len(genes),
        len(keep_cells_for),
        int((targets[rows] == control_label).sum()),
        len(mean_targets),
    )

    totals = np.asarray(handle["obs"][total_counts_key][:], dtype=np.float64)
    kept = np.zeros((rows.size, len(genes)), dtype=np.float32)
    sums = np.zeros((len(mean_targets), len(genes)), dtype=np.float64)
    panel_sum = np.zeros(rows.size, dtype=np.float64)

    data = matrix["data"]
    indices = matrix["indices"]
    indptr = np.asarray(matrix["indptr"][:])
    for column, gene in enumerate(genes):
        start, stop = int(indptr[position[gene]]), int(indptr[position[gene] + 1])
        if stop <= start:
            continue
        cell_rows = np.asarray(indices[start:stop])
        values = np.asarray(data[start:stop], dtype=np.float64)

        here = slot[cell_rows]
        taken = here >= 0
        if taken.any():
            # Normalise as the value is placed: counts / that cell's own total * target_sum.
            scaled = values[taken] / totals[cell_rows[taken]] * target_sum
            kept[here[taken], column] = np.log1p(scaled) if log1p else scaled
            panel_sum[here[taken]] += values[taken]

        where = mean_slot[cell_rows]
        contributing = where >= 0
        if contributing.any():
            scaled = values[contributing] / totals[cell_rows[contributing]] * target_sum
            np.add.at(
                sums[:, column],
                where[contributing],
                np.log1p(scaled) if log1p else scaled,
            )
        if column % 500 == 0:
            logger.info("panel gene %d of %d (%s)", column, len(genes), gene)

    check_totals(panel_sum, totals[rows])
    handle.close()

    # A mean over cells, including the zeros a sparse column never stored: divide by the
    # perturbation's cell count, not by the number of cells that had a nonzero value. Dividing by
    # the latter would report the mean of the EXPRESSING cells and inflate every quiet gene.
    means = {
        gene: (sums[i] / mean_counts[i]).astype(np.float64)
        for i, gene in enumerate(mean_targets)
        if mean_counts[i] > 0
    }
    return CellPanel(
        genes=genes,
        cells=kept,
        cell_target=targets[rows],
        cell_batch=batches[rows],
        means=means,
        mean_counts={
            gene: int(mean_counts[i]) for i, gene in enumerate(mean_targets) if mean_counts[i] > 0
        },
        control_label=control_label,
    )
