"""Adapter to Arc Institute's cell-eval2, which produces the reported numbers.

Our own metrics in :mod:`geneflow.evaluation.metrics` stay, because they are fast enough to
watch during training. They are not the result. The headline numbers come from cell-eval2's
``vcc2026`` preset, which is what the challenge scores, so the write-up quotes that and nothing
else.

What cell-eval2 expects, from its README:

* two AnnData ``.h5ad`` files, predicted and real;
* ``pert_col`` naming the obs column holding the target gene (``target_gene`` in the examples);
* ``control`` naming the control label in that column (``non-targeting``);
* ``input_type``, with ``"counts"`` the usual choice.

Run it with::

    cell-eval2 run -ap pred.h5ad -ar real.h5ad --preset vcc2026 \\
        --pert-col target_gene --control non-targeting -o out/

Two of its rules bite on anything this model produces, and both are checked before writing
rather than discovered after a cluster job:

1. ``validate_input`` **refuses fractional values** when ``input_type="counts"``. Our decoder
   emits expected counts, which are fractional by construction, so a prediction has to be
   rounded or sampled, or declared as something other than counts. That is a modelling choice,
   not a formatting detail, so :func:`prepare_counts` makes it explicit and refuses to guess.
2. Cell-level checks run only on perturbations with **at least 50 cells on both sides**. Since
   we choose how many control cells to transport, falling below that is self-inflicted and
   worth catching early.

**This project's choice on (1) is Poisson sampling** (``counts_mode="sample"``), set in
``configs/eval/*.yaml`` and carried into every written prediction. Rounding was the alternative.
Sampling wins because the NB decoder's expected counts are the parameter of a count likelihood,
not a measurement: drawing from it is the decoder's own generative story, and it preserves
cell-to-cell spread, which the population metrics are measuring and which rounding flattens. The
cost is sampling noise in the predicted population mean, which matters less than the spread
because every effect metric averages over cells anyway. Anything quoting these numbers should say
so, since a run scored after rounding is not comparable with one scored after sampling.

Interface details the README does not pin down — var naming, gene-ordering rules, and whether
it wants per-cell or pseudobulk input — are not guessed at here. Per-cell is implied by the
obs-column language. Confirm against ``docs/tutorial.md`` and ``docs/vcc2026_metrics/`` before
trusting a submission, and treat :data:`CELL_EVAL_UNVERIFIED` as the list of what to check.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

#: Settled on 2026-12-27 by reading cell-eval2 0.23.0's own source, not its README. Kept as a
#: record of what was checked and how, because each of these was wrong in a way no error would
#: have surfaced -- a mismatched var convention scores the wrong genes and still returns numbers.
CELL_EVAL_VERIFIED = {
    "package": (
        "`cell-eval2` (0.23.0) is a DIFFERENT distribution from `cell-eval` (0.8.2). The latter "
        "is the 2025 tool and has no vcc2026 profile at all; its `vcc` profile is three metrics. "
        "Reading the wrong one yields a confident, wrong description of the competition."
    ),
    "var naming": (
        "Agnostic. cell-eval2 compares the predicted and real var indexes only against each "
        "other, so symbols and Ensembl IDs are equally acceptable provided both sides agree."
    ),
    "var order": (
        "MUST match exactly. The check is np.array_equal on the two var indexes, so reordered "
        "columns raise rather than being realigned -- membership is not enough."
    ),
    "per-cell or pseudobulk": (
        "Neither, in the sense the question assumed: competition.COMPARISON_STATISTIC is 'mean', "
        "so every vcc2026 metric is computed against the per-perturbation mean. The genuinely "
        "cell-level metrics (cell_cov_corr, cell_cov_eig_ratio, cell_cov_ccc) are in a separate "
        "`cell` profile the competition does not use. No decoder is needed to score the "
        "closed-form arms on the full competition set."
    ),
    "cell floor": (
        "context.MIN_CELLS is 4 for the mean-based metrics. The larger `min_cells` gate in "
        "cellstream applies only to the covariance metrics, which vcc2026 does not include."
    ),
}

#: Still unsettled.
CELL_EVAL_UNVERIFIED = (
    "whether `counts` validation accepts our clamped, resampled control cells, which are "
    "continuous but neither discrete nor fractional -- a narrow window to land in",
)

#: cell-eval2's own defaults, from EvalConfig. `pert_col` is the trap: it is 'target', where our
#: column is 'target_gene', so it has to be passed explicitly or the scorer finds no perturbations.
CELL_EVAL_PERT_COL = "target"
DEFAULT_PERT_COL = "target_gene"
DEFAULT_CONTROL = "non-targeting"
DEFAULT_PRESET = "vcc2026"
DEFAULT_INPUT_TYPE = "counts"
DEFAULT_TARGET_SUM = 1e6
BULK_TARGET_SUM = 50_000.0

#: The ten metrics the 2026 competition scores, in the package's own order.
VCC2026_METRICS = (
    "pds_cosine",
    "expr_mse_unbiased",
    "expr_mse_unbiased_capped",
    "expr_distance_unbiased",
    "expr_real_mass_ratio",
    "expr_mse_unbiased_capped_norm",
    "de_wilcoxon_lfc_nmae",
    "de_wilcoxon_direction_fidelity_yield_raw",
    "de_wilcoxon_direction_reach_raw",
    "de_wilcoxon_sig_jaccard",
)

#: Below this, cell-eval2 skips a perturbation entirely. Four, not the 50 this once claimed: at
#: any cap we use, essentially every held-out perturbation qualifies.
MIN_CELLS_PER_PERTURBATION = 4


def prepare_counts(
    expression: np.ndarray,
    mode: str,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Turn the decoder's expected counts into something ``input_type="counts"`` accepts.

    The decoder predicts a *mean* per gene, which is fractional. cell-eval2 rejects fractional
    values declared as counts, so one of these has to be chosen deliberately:

    * ``"sample"`` — draw Poisson counts around the predicted mean. Keeps the count model
      honest and puts realistic cell-to-cell spread into the predicted population, which is what
      a population metric is measuring. Adds sampling noise to the population mean.
    * ``"round"`` — round to the nearest integer. No added noise, but it understates the spread
      of the predicted population, and the spread is part of what is being scored.
    * ``"none"`` — leave the values alone. Then do **not** declare ``input_type="counts"``, or
      cell-eval2 will refuse the file.

    Args:
        expression: Predicted expression, shape ``(n_cells, n_genes)``, non-negative.
        mode: ``"sample"``, ``"round"`` or ``"none"``.
        rng: Generator for ``"sample"``; seeded for reproducibility.

    Returns:
        The prepared matrix, same shape.
    """
    if mode not in {"sample", "round", "none"}:
        raise ValueError(f"unknown mode {mode!r}; expected 'sample', 'round' or 'none'")
    expression = np.asarray(expression, dtype=np.float32)
    if (expression < 0).any():
        raise ValueError("predicted expression has negative values; counts cannot be negative")

    if mode == "none":
        return expression
    if mode == "round":
        return np.rint(expression).astype(np.float32)
    generator = rng if rng is not None else np.random.default_rng(0)
    return generator.poisson(expression).astype(np.float32)


def check_fractional(expression: np.ndarray, input_type: str) -> None:
    """Fail early on the error cell-eval2's ``validate_input`` would raise.

    Raises:
        ValueError: If ``input_type`` is ``"counts"`` and the matrix holds fractional values.
    """
    if input_type != "counts":
        return
    values = np.asarray(expression)
    if not np.allclose(values, np.rint(values)):
        offending = float(values[~np.isclose(values, np.rint(values))][0])
        raise ValueError(
            f"input_type='counts' but the matrix holds fractional values (e.g. {offending}); "
            "cell-eval2's validate_input will refuse this. Pass it through prepare_counts with "
            "mode='sample' or 'round', or declare a different input_type."
        )


def check_cells_per_perturbation(
    target_genes: Sequence[str],
    control_label: str = DEFAULT_CONTROL,
    minimum: int = MIN_CELLS_PER_PERTURBATION,
) -> dict[str, int]:
    """Report perturbations with too few cells for cell-eval2's cell-level checks.

    How many control cells to transport is our choice, so landing below the threshold is
    self-inflicted. This returns rather than raises: a thin perturbation is usually a reason to
    sample more cells, not to abort a finished run.

    Args:
        target_genes: One entry per predicted cell.
        control_label: The non-targeting label, which is counted but not required to clear the
            threshold in the same way.
        minimum: The threshold.

    Returns:
        ``{target_gene: n_cells}`` for perturbations below ``minimum``, control excluded.
    """
    counts: dict[str, int] = {}
    for gene in target_genes:
        counts[gene] = counts.get(gene, 0) + 1
    return {
        gene: n for gene, n in sorted(counts.items()) if n < minimum and gene != control_label
    }


def check_genes_match(predicted_genes: Sequence[str], real_genes: Sequence[str]) -> None:
    """Refuse a prediction whose gene space differs from the reference.

    The README does not state whether cell-eval2 reorders var itself. Rather than rely on it,
    this requires the same genes in the same order: a silent misalignment scores a model against
    the wrong genes and still produces a plausible-looking number.
    """
    if list(predicted_genes) == list(real_genes):
        return
    missing = sorted(set(real_genes) - set(predicted_genes))
    extra = sorted(set(predicted_genes) - set(real_genes))
    if missing or extra:
        raise ValueError(
            f"gene spaces differ: {len(missing)} missing (e.g. {missing[:3]}), "
            f"{len(extra)} unexpected (e.g. {extra[:3]})"
        )
    raise ValueError(
        "same genes but in a different order; reindex the prediction onto the reference's var "
        "order before writing"
    )


def build_run_command(
    pred_path: str | Path,
    real_path: str | Path,
    out_dir: str | Path,
    preset: str = DEFAULT_PRESET,
    pert_col: str = DEFAULT_PERT_COL,
    control: str = DEFAULT_CONTROL,
    input_type: str = "counts",
) -> list[str]:
    """The ``cell-eval2 run`` invocation for a prediction.

    Returned rather than executed: scoring is a deliberate step, and on the cluster it belongs in
    a submit script next to the training jobs.
    """
    return [
        "cell-eval2",
        "run",
        "-ap",
        str(pred_path),
        "-ar",
        str(real_path),
        "--preset",
        preset,
        "--pert-col",
        pert_col,
        "--control",
        control,
        "--input-type",
        input_type,
        "-o",
        str(out_dir),
    ]


def write_predictions(
    path: str | Path,
    expression: np.ndarray,
    target_genes: Sequence[str],
    gene_names: Sequence[str],
    reference_genes: Sequence[str] | None = None,
    input_type: str = "counts",
    pert_col: str = DEFAULT_PERT_COL,
) -> Path:
    """Write predictions as the ``.h5ad`` cell-eval2 reads.

    Validates before writing, since every check here is cheaper than a failed scoring run.

    Args:
        path: Destination ``.h5ad``.
        expression: Predicted expression, shape ``(n_cells, n_genes)``.
        target_genes: Target gene per predicted cell, length ``n_cells``; control cells carry
            the control label.
        gene_names: Column names of ``expression``.
        reference_genes: The real AnnData's gene order, checked against if given.
        input_type: Declared to cell-eval2; ``"counts"`` triggers its fractional check.
        pert_col: The obs column to write the target genes into.
    """
    expression = np.asarray(expression)
    if expression.shape[0] != len(target_genes):
        raise ValueError(
            f"{expression.shape[0]} cells but {len(target_genes)} target genes"
        )
    if expression.shape[1] != len(gene_names):
        raise ValueError(f"{expression.shape[1]} columns but {len(gene_names)} gene names")

    check_fractional(expression, input_type)
    if reference_genes is not None:
        check_genes_match(gene_names, reference_genes)

    import anndata as ad
    import pandas as pd
    from scipy import sparse

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    obs = pd.DataFrame(
        {pert_col: pd.Categorical([str(gene) for gene in target_genes])},
        index=pd.Index([f"cell_{i}" for i in range(expression.shape[0])], name="cell_id"),
    )
    var = pd.DataFrame(index=pd.Index([str(name) for name in gene_names], name="gene"))

    # Sparse on the way out: a predicted population is mostly zeros after Poisson sampling at
    # single-cell depth, and a dense 18,000-gene block over every perturbation is the difference
    # between a file that fits on /work3 and one that does not.
    matrix = sparse.csr_matrix(np.asarray(expression, dtype=np.float32))
    adata = ad.AnnData(X=matrix, obs=obs, var=var)
    adata.uns["geneflow_input_type"] = input_type
    adata.write_h5ad(destination, compression="gzip")
    return destination


def score_with_cell_eval(
    predicted: np.ndarray,
    predicted_labels: Sequence[str],
    real: np.ndarray,
    real_labels: Sequence[str],
    gene_names: Sequence[str],
    *,
    preset: str = DEFAULT_PRESET,
    pert_col: str = DEFAULT_PERT_COL,
    control: str = DEFAULT_CONTROL,
    input_type: str = DEFAULT_INPUT_TYPE,
    counts_mode: str = "round",
    seed: int = 0,
) -> dict[str, float]:
    """Score a prediction with cell-eval2 itself, rather than with our implementation of it.

    Every contract below was established by running 0.23.0 against small synthetic cases, because
    each fails in a way that returns a number rather than an error, or an error that names the
    wrong cause:

    * **Fractional values are refused under ``input_type="counts"``.** Our arms add a continuous
      predicted shift to real control counts, which is fractional, so ``counts_mode`` must round or
      resample. Tested: integer counts accepted, rounded shift accepted, continuous shift refused
      with "declared input_type='counts' but values are fractional".
    * **``pert_col`` must be passed.** cell-eval2 defaults to ``"target"`` and ours is
      ``"target_gene"``; unpassed, it finds no perturbations rather than erroring informatively.
    * **The perturbation labels must themselves name genes in ``var``.** Otherwise it raises
      "no target resolves to a gene in the reference feature index", which reads as a symbol
      mismatch when it can equally mean the panel does not contain the perturbed gene at all.
    * **Both sides share one ``var`` order**, compared with ``np.array_equal``; a reordering raises
      rather than being realigned, so one ``gene_names`` is used for both.

    Args:
        predicted: Predicted expression, ``(n_cells, n_genes)``.
        predicted_labels: Perturbation label per predicted cell.
        real: Observed expression, ``(n_cells, n_genes)``; need not match ``predicted`` in rows.
        real_labels: Perturbation label per observed cell.
        gene_names: Column names, used for both sides.
        preset: Metric profile; ``vcc2026`` is the competition's.
        pert_col: Name for the perturbation column in ``obs``.
        control: The control label, which must appear in both label sets.
        input_type: ``counts`` or ``lognorm``; the competition pins ``counts``.
        counts_mode: Passed to :func:`prepare_counts`.
        seed: For ``counts_mode="sample"``.

    Returns:
        ``{metric: value}`` as cell-eval2 reports it, plus ``n_perturbations_scored``.

    Raises:
        RuntimeError: If cell-eval2 is not installed, naming the right distribution -- `cell-eval`
            and `cell-eval2` are different packages and the former silently offers a different
            profile under a similar name.
    """
    try:
        import anndata as ad
        import pandas as pd
        from cell_eval2 import EvalConfig, competition, compute_metrics
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "cell-eval2 is not installed. Install `cell-eval2`, NOT `cell-eval`: they are "
            "different distributions, and `cell-eval` has no vcc2026 profile but does have a "
            "`vcc` profile of three metrics, which is easy to report as the competition's."
        ) from exc

    if preset not in competition.PROFILES:
        raise ValueError(
            f"unknown preset {preset!r}; cell-eval2 offers {sorted(competition.PROFILES)}"
        )

    genes = [str(name) for name in gene_names]
    targets = {label for label in predicted_labels if label != control}
    unknown = sorted(targets - set(genes))
    if unknown:
        raise ValueError(
            f"{len(unknown)} perturbation labels are not genes in the panel, e.g. {unknown[:5]}. "
            "cell-eval2 resolves every target against var and fails on the whole run, so this is "
            "checked here where the cause is still visible."
        )

    prepared = prepare_counts(predicted, counts_mode, np.random.default_rng(seed))
    check_fractional(prepared, input_type)

    def frame(matrix: np.ndarray, labels: Sequence[str]) -> ad.AnnData:
        return ad.AnnData(
            X=np.asarray(matrix, dtype=np.float32),
            obs=pd.DataFrame(
                {pert_col: list(labels)}, index=[str(i) for i in range(len(labels))]
            ),
            # One index object for both sides: the comparison is array_equal, not set equality.
            var=pd.DataFrame(index=pd.Index(genes, dtype=str)),
        )

    config = EvalConfig(
        metrics=list(competition.PROFILES[preset]),
        pert_col=pert_col,
        control=control,
    )
    result = compute_metrics(
        frame(prepared, predicted_labels),
        frame(real, real_labels),
        config=config,
    )

    scores = _flatten_cell_eval_result(result)
    scores["n_perturbations_scored"] = float(len(targets))
    return scores


def _flatten_cell_eval_result(result: object) -> dict[str, float]:
    """Reduce whatever cell-eval2 returns to ``{metric: value}``.

    Its return shape is a per-perturbation table, and the reported figure is the mean across
    perturbations. Averaging is done here, explicitly, rather than relying on a summary field
    whose definition could differ between versions.
    """
    import pandas as pd

    frame = result
    if isinstance(result, tuple):  # (metrics, de_results) in some versions
        frame = result[0]
    if not isinstance(frame, pd.DataFrame):
        if hasattr(frame, "to_pandas"):  # a polars frame
            frame = frame.to_pandas()
        else:
            raise TypeError(f"cell-eval2 returned {type(frame)!r}, which has no table to average")

    # 0.23.0 returns LONG format: one row per (perturbation, metric), with the number in a column
    # literally called "value". Averaging every numeric column, as the wide branch below does,
    # collapses the whole profile into a single mean over ten incommensurable metrics -- a figure
    # that looks like a score, sits in the table where a score belongs, and means nothing. It
    # reported 0.4398 for the floor and 0.4387 for bilinear, which is an average of correlations,
    # mean squared errors and Jaccard indices.
    long_columns = {"metric", "value"}
    if long_columns <= set(frame.columns):
        values = pd.to_numeric(frame["value"], errors="coerce")
        scores: dict[str, float] = {}
        for metric, rows in frame.assign(_value=values).groupby("metric", sort=False):
            numbers = rows["_value"]
            if not numbers.notna().any():
                # Reported rather than dropped: a metric that is NaN for every perturbation has
                # been gated out on the real side, and silently omitting it from the table reads
                # as "we did not compute it" instead of "it did not apply".
                scores[f"{metric}__all_nan"] = 1.0
                continue
            scores[str(metric)] = float(numbers.mean())  # pandas mean skips NaN
            missing = int(numbers.isna().sum())
            if missing:
                scores[f"{metric}__n_omitted"] = float(missing)
        return scores

    scores = {}
    for column in frame.columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.notna().any():
            scores[str(column)] = float(values.mean())
    return scores
