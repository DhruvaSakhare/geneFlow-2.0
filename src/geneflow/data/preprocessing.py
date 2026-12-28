"""Expression preprocessing.

Kept thin for the seven-line Perturb-seq collection: the foundation-model encoders expect
raw-ish counts, so it is normalisation and gene selection only, no scaling or PCA.

KOLF2.1J adds one step, :func:`zscore_against_ntc`, which is that atlas's own batch handling:
every cell is z-scored against the non-targeting controls of its own batch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData


def normalise_counts(
    counts: np.ndarray,
    target_sum: float | None = 1e4,
    log1p: bool = True,
) -> np.ndarray:
    """Library-size normalise counts, optionally log1p-transforming them.

    Args:
        counts: Raw counts, shape ``(n_cells, n_genes)``.
        target_sum: Counts per cell after normalisation, or ``None`` to leave the counts alone.
            ``None`` exists for cell-eval2's ``vcc2026`` profile, which pins
            ``input_type="counts"`` and rejects fractional values: library-size scaling divides by
            a per-cell total, so it makes integer counts fractional even with ``log1p`` off. Before
            this, turning off ``log1p`` looked like it produced counts and did not, and the scorer
            rejected the REAL side of the comparison rather than the prediction -- which reads as a
            problem with the model's output when it is a problem with the data's units.
        log1p: Whether to apply ``log(1 + x)`` afterwards.

    Returns:
        The normalised matrix, same shape, dtype float32.
    """
    counts = np.asarray(counts, dtype=np.float32)
    if target_sum is None:
        return np.log1p(counts) if log1p else counts
    totals = counts.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    out = counts * (target_sum / totals)
    return np.log1p(out) if log1p else out


#: Gene-selection criteria. The three ``seurat``/``cell_ranger`` names are scanpy's and carry
#: scanpy's own expectations about the data (``seurat_v3`` wants raw counts, ``seurat`` and
#: ``cell_ranger`` want log data). ``variance`` is this module's own and is the only one that is
#: defined on a matrix which has already been z-scored against same-batch controls, because a
#: z-scored value is negative half the time and a dispersion (variance over mean) is meaningless
#: there. KOLF2.1J is z-scored, so the loader defaults to ``variance``.
HVG_FLAVORS = ("variance", "seurat_v3", "seurat", "cell_ranger")


def select_genes(
    adata: AnnData | np.ndarray,
    n_top: int = 4000,
    flavor: str = "variance",
    batch_key: str | None = "cell_line",
    gene_names: Sequence[str] | None = None,
    batches: Sequence[str] | None = None,
) -> list[str]:
    """Choose highly variable genes, computed within cell line and pooled across lines.

    The decoder's output space is these genes, and the latent encoder is fitted over them, so
    this is as much a part of the fit as the PCA basis is: **pass training cells only**. Selecting
    the panel on a matrix that includes the held-out line or the held-out perturbations chooses
    the genes by what the model is about to be scored on.

    Selecting per batch and pooling by median rank avoids a gene set dominated by whichever line
    contributes the most cells. A gene that is variable in one line of seven and flat in the rest
    ranks poorly, which is the intent: the panel should be what the contexts have in common.

    Args:
        adata: An :class:`anndata.AnnData`, or an expression matrix of shape
            ``(n_cells, n_genes)`` with ``gene_names`` alongside.
        n_top: Panel size. More genes than the data has returns all of them rather than failing.
        flavor: One of :data:`HVG_FLAVORS`. The scanpy flavors are delegated to scanpy, so a run
            that wants exactly ``scanpy.pp.highly_variable_genes`` gets it; ``variance`` is the
            trend-residual criterion described above and is defined for any real-valued matrix.
        batch_key: ``obs`` column to compute within, for the AnnData form. ``None`` pools every
            cell into one batch.
        gene_names: Columns of ``adata`` when it is a plain matrix.
        batches: Batch label per cell when ``adata`` is a plain matrix; overrides ``batch_key``.

    Returns:
        The selected gene symbols, in the order they appear in the input's gene list, so that two
        runs over the same data agree on both the set and the column order. ``variance`` returns
        exactly ``n_top``; the scanpy flavors return whatever scanpy marks as highly variable,
        which with its binning can be a few more.
    """
    if flavor not in HVG_FLAVORS:
        raise ValueError(f"unknown HVG flavor {flavor!r}; expected one of {HVG_FLAVORS}")
    if n_top < 1:
        raise ValueError(f"n_top must be at least 1, got {n_top}")

    matrix, names, labels = _hvg_inputs(adata, gene_names, batch_key, batches)
    if matrix.shape[0] == 0:
        raise ValueError("no cells to select genes from")
    if n_top >= len(names):
        return list(names)

    if flavor != "variance":
        return _select_genes_scanpy(matrix, names, labels, n_top=n_top, flavor=flavor)

    # Rank within each batch, then pool by median rank. Mean rank would let one line's extreme
    # ordering carry a gene; the median needs most of the lines to agree.
    ranks = np.empty((len(set(labels)), len(names)), dtype=np.float64)
    for i, batch in enumerate(sorted(set(labels))):
        scores = _variance_residual(matrix[np.asarray(labels) == batch])
        order = np.argsort(-scores, kind="stable")
        ranks[i, order] = np.arange(len(names), dtype=np.float64)
    pooled = np.median(ranks, axis=0)
    # Ties broken by the gene's position, so the result does not depend on numpy's sort details.
    chosen = set(np.lexsort((np.arange(len(names)), pooled))[:n_top].tolist())
    return [gene for i, gene in enumerate(names) if i in chosen]


def _hvg_inputs(
    adata: AnnData | np.ndarray,
    gene_names: Sequence[str] | None,
    batch_key: str | None,
    batches: Sequence[str] | None,
) -> tuple[np.ndarray, list[str], list[str]]:
    """The matrix, its gene names and one batch label per cell, from either input form."""
    if hasattr(adata, "obs") and hasattr(adata, "var"):
        matrix = adata.X
        matrix = np.asarray(matrix.toarray() if hasattr(matrix, "toarray") else matrix)
        names = [str(name) for name in adata.var_names]
        if batches is not None:
            labels = [str(value) for value in batches]
        elif batch_key and batch_key in adata.obs.columns:
            labels = [str(value) for value in adata.obs[batch_key]]
        else:
            labels = ["all"] * matrix.shape[0]
    else:
        matrix = np.asarray(adata, dtype=np.float32)
        if gene_names is None:
            raise ValueError("gene_names is required when select_genes is given a plain matrix")
        names = [str(name) for name in gene_names]
        labels = (
            [str(value) for value in batches]
            if batches is not None
            else ["all"] * matrix.shape[0]
        )

    if matrix.ndim != 2:
        raise ValueError(f"expression must be 2-D, got shape {matrix.shape}")
    if matrix.shape[1] != len(names):
        raise ValueError(f"{matrix.shape[1]} columns but {len(names)} gene names")
    if len(labels) != matrix.shape[0]:
        raise ValueError(f"{len(labels)} batch labels for {matrix.shape[0]} cells")
    return np.asarray(matrix, dtype=np.float32), names, labels


def _variance_residual(matrix: np.ndarray, n_bins: int = 20, eps: float = 1e-8) -> np.ndarray:
    """How much more a gene varies than genes at its expression level do.

    Variance alone picks the highly expressed genes, because variance grows with the mean in
    count data and with the number of cells a gene is detected in. The expected variance at each
    expression level is estimated by binning genes on their mean and taking the bin's median log
    variance; the score is the residual. Binning rather than a loess fit keeps this free of a
    further dependency and is what ``cell_ranger``-style selection does anyway.

    Defined for z-scored input too: the mean is then near zero for every gene, every gene lands
    in much the same bin, and the score degenerates to plain variance — which is the right answer
    for data that has already been centred and scaled per gene.
    """
    mean = matrix.mean(axis=0)
    variance = matrix.var(axis=0)
    log_variance = np.log(variance + eps)
    expected = np.zeros_like(log_variance)

    # A bin's median is only an estimate of the trend if the bin holds enough genes; with one
    # gene per bin every residual would be zero and the score would say nothing. Below ~50 genes
    # there is no trend to fit and the whole panel becomes one bin, i.e. plain variance.
    order = np.argsort(mean, kind="stable")
    bins = np.array_split(order, max(1, min(n_bins, len(mean) // 50)))
    for genes in bins:
        if len(genes):
            expected[genes] = np.median(log_variance[genes])
    return log_variance - expected


def _select_genes_scanpy(
    matrix: np.ndarray,
    names: list[str],
    labels: list[str],
    n_top: int,
    flavor: str,
) -> list[str]:
    """Delegate to ``scanpy.pp.highly_variable_genes`` for the flavors that are scanpy's.

    Imported here rather than at module import: the loader's hot path does not need scanpy, and
    this module is imported by everything that touches expression.
    """
    import anndata
    import pandas as pd
    import scanpy as sc

    frame = anndata.AnnData(
        X=matrix.copy(),
        obs=pd.DataFrame(
            {"batch": pd.Categorical(labels)},
            index=[str(i) for i in range(len(labels))],
        ),
        var=pd.DataFrame(index=pd.Index(names)),
    )
    n_batches = len(set(labels))
    sc.pp.highly_variable_genes(
        frame,
        n_top_genes=n_top,
        flavor=flavor,
        batch_key="batch" if n_batches > 1 else None,
    )
    selected = set(frame.var_names[frame.var["highly_variable"].to_numpy()])
    return [gene for gene in names if gene in selected]


def align_genes(
    counts: np.ndarray,
    source_genes: Sequence[str],
    target_genes: Sequence[str],
    fill: float = 0.0,
) -> np.ndarray:
    """Reindex an expression matrix onto ``target_genes``, filling genes a dataset did not measure.

    Datasets differ in which genes they report; the encoder is gene-set agnostic, but the decoder
    is not, so its training targets must share one gene space. See
    :mod:`geneflow.data.harmonise` for choosing that space.

    A filled column is not an observation. ``fill=0.0`` is convenient, not true, and if the
    target space contains genes a dataset never measured, the reconstruction loss should be
    masked with :meth:`~geneflow.data.harmonise.GeneSpace.observed_mask` rather than trained
    against the fill value.

    Args:
        counts: Expression, shape ``(n_cells, len(source_genes))``.
        source_genes: The columns of ``counts``, in order.
        target_genes: The gene space to reindex onto, in order.
        fill: Value for genes absent from ``source_genes``.

    Returns:
        Shape ``(n_cells, len(target_genes))``, dtype float32.

    Raises:
        ValueError: If ``source_genes`` does not match the matrix's width, or repeats a gene.
    """
    counts = np.asarray(counts, dtype=np.float32)
    source_genes = list(source_genes)
    target_genes = list(target_genes)

    if counts.ndim != 2:
        raise ValueError(f"counts must be 2-D, got shape {counts.shape}")
    if len(source_genes) != counts.shape[1]:
        raise ValueError(
            f"source_genes has {len(source_genes)} entries but counts has {counts.shape[1]} "
            "columns"
        )
    if len(set(source_genes)) != len(source_genes):
        raise ValueError("source_genes repeats a gene; the column to take is ambiguous")

    position = {gene: i for i, gene in enumerate(source_genes)}
    out = np.full((counts.shape[0], len(target_genes)), fill, dtype=np.float32)
    taken = [(i, position[gene]) for i, gene in enumerate(target_genes) if gene in position]
    if taken:
        destination, source = zip(*taken, strict=True)
        out[:, list(destination)] = counts[:, list(source)]
    return out


def zscore_against_ntc(
    counts: np.ndarray,
    batches: Sequence[str],
    is_control: Sequence[bool],
    eps: float = 1e-8,
    min_controls: int = 10,
) -> np.ndarray:
    """Z-score each cell against the non-targeting controls of its own batch.

    This is the batch handling the KOLF2.1J atlas uses. Each gene is centred and scaled by the
    mean and standard deviation of that gene across the **same batch's** NTC cells, so a cell's
    values become "how far from an unperturbed cell processed alongside it". Batch effects that
    hit controls and perturbed cells alike cancel; what survives is the perturbation.

    Centring on same-batch controls rather than a global mean is the part that matters. A global
    mean would leave each batch's offset in the data, and with three batches the model could
    learn the batch instead of the perturbation.

    Args:
        counts: Normalised expression, shape ``(n_cells, n_genes)``. Normalise before z-scoring,
            not after.
        batches: Batch label per cell, length ``n_cells``.
        is_control: True for non-targeting control cells, length ``n_cells``.
        eps: Floor on the standard deviation, for genes a batch's controls never express.
        min_controls: Minimum NTC cells a batch needs. Below it the batch's statistics are noise
            and scaling by them would amplify it.

    Returns:
        Z-scored expression, same shape, dtype float32.

    Raises:
        ValueError: If a batch has too few control cells, or none at all.
    """
    counts = np.asarray(counts, dtype=np.float32)
    batches = np.asarray(batches)
    is_control = np.asarray(is_control, dtype=bool)

    if len(batches) != counts.shape[0] or len(is_control) != counts.shape[0]:
        raise ValueError(
            f"batches ({len(batches)}) and is_control ({len(is_control)}) must have one entry "
            f"per cell ({counts.shape[0]})"
        )

    out = np.empty_like(counts)
    for batch in np.unique(batches):
        in_batch = batches == batch
        controls = in_batch & is_control
        n_controls = int(controls.sum())
        if n_controls < min_controls:
            raise ValueError(
                f"batch {batch!r} has {n_controls} non-targeting control cells, "
                f"below min_controls={min_controls}; it cannot be normalised against itself"
            )
        reference = counts[controls]
        mean = reference.mean(axis=0)
        std = reference.std(axis=0)
        out[in_batch] = (counts[in_batch] - mean) / np.maximum(std, eps)
    return out


def filter_by_de_count(
    perturbations: Sequence[str],
    n_degs: Mapping[str, int],
    min_degs: int = 10,
) -> list[str]:
    """Keep only perturbations with at least ``min_degs`` differentially expressed genes.

    Most CRISPRi knockdowns do very little that is measurable. In KOLF2.1J, 11,739 genes were
    targeted and only 1,332 perturbations clear ten DEGs. Training on the rest asks the model to
    predict a response that is mostly noise, and scoring on them flatters any method that
    predicts nothing.

    Keeping it selectable rather than hard-coded, because "what counts as a real effect" is a
    choice the write-up has to defend, not a fact.

    Args:
        perturbations: Target genes to filter.
        n_degs: DEG count per target gene. A perturbation absent from this mapping is dropped.
        min_degs: Threshold, inclusive.

    Returns:
        The surviving target genes, order preserved.
    """
    return [p for p in perturbations if n_degs.get(p, 0) >= min_degs]


def select_genes_by_detectability(
    controls: np.ndarray,
    n_top: int,
    gene_names: Sequence[str],
    *,
    min_mean: float = 0.1,
    batches: Sequence[str] | None = None,
) -> list[str]:
    """A panel chosen for where a shift would be *visible*, from control cells alone.

    The default panel is highly variable genes, a convention inherited from clustering, where the
    goal is separating cell types. That is a different problem from this one. Two consequences,
    both of which this function is a response to:

    * **Selecting on variance picks noisy genes.** A gene that varies a lot between control cells
      often varies for reasons unrelated to any perturbation -- cell cycle phase, stress, capture
      depth. Those are precisely the genes in which a real shift is hardest to see, because the
      shift has to clear that spread.
    * **A gene that is high and FLAT is close to ideal**, not useless. Steady expression across
      controls means a small denominator, so a knockdown-induced shift stands out. What cannot be
      measured is a gene that is absent, or one whose control spread swallows any real change.

    So the criterion is detectability rather than variability: expressed enough to measure, then
    ranked by LOW dispersion relative to expression. The statistic is the coefficient of variation,
    standard deviation over mean, which makes "stable for how bright it is" comparable across the
    expression range -- a raw standard deviation would simply re-rank by brightness, since in count
    data spread grows with the mean.

    Using controls alone is also what makes the panel independent of the thing being measured. The
    default path computes its variance over a matrix that stacks control AND perturbed cells, so it
    partly selects genes that respond -- a mild leak of the kind of gene that moves, which inflates
    every arm and the floor alike.

    Args:
        controls: Control cells only, shape ``(n_cells, n_genes)``. Passing perturbed cells here
            defeats the purpose of the function.
        n_top: Panel size. Fewer qualifying genes than this returns all that qualify.
        gene_names: Columns of ``controls``.
        min_mean: Detection floor on mean expression. A gene below it cannot carry a measurable
            shift in either direction, so its dispersion is not worth ranking.
        batches: Batch label per cell. Given, the statistic is computed within each batch and
            averaged, so a gene that looks variable only because batches sit at different levels is
            not penalised for that.

    Returns:
        The selected symbols, in the order they appear in ``gene_names`` -- matching
        :func:`select_genes`, so two panels can be compared column by column.
    """
    controls = np.asarray(controls, dtype=np.float32)
    if controls.ndim != 2:
        raise ValueError(f"controls must be 2-D, got shape {controls.shape}")
    if controls.shape[1] != len(gene_names):
        raise ValueError(
            f"controls has {controls.shape[1]} columns and {len(gene_names)} gene names"
        )
    if controls.shape[0] == 0:
        raise ValueError(
            "no control cells to select on. This function deliberately refuses to fall back to "
            "the perturbed cells, since selecting on those is what it exists to avoid."
        )

    def dispersion(block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = block.mean(axis=0)
        std = block.std(axis=0)
        safe = np.where(mean > 0, mean, np.inf)  # an unexpressed gene gets infinite CV, so last
        return mean, std / safe

    if batches is not None:
        labels = np.asarray(batches)
        if len(labels) != controls.shape[0]:
            raise ValueError(f"{len(labels)} batch labels for {controls.shape[0]} control cells")
        means, cvs = [], []
        for label in np.unique(labels):
            block = controls[labels == label]
            if block.shape[0] < 2:  # a single cell has no spread to measure
                continue
            mean, cv = dispersion(block)
            means.append(mean)
            cvs.append(cv)
        if not means:
            raise ValueError("no batch has two or more control cells, so no spread is measurable")
        mean_expression = np.mean(means, axis=0)
        coefficient = np.mean(cvs, axis=0)
    else:
        mean_expression, coefficient = dispersion(controls)

    eligible = np.flatnonzero(mean_expression >= min_mean)
    if eligible.size == 0:
        raise ValueError(
            f"no gene has mean control expression at or above {min_mean}; the floor is above the "
            "data's range, which usually means the matrix is not in the units assumed"
        )
    # Lowest coefficient of variation first: stable for how brightly it is expressed.
    ranked = eligible[np.argsort(coefficient[eligible], kind="stable")][:n_top]
    return [str(gene_names[i]) for i in sorted(ranked)]
