"""Running the calibrated evaluation over one cell line: controls, DRF, and model scores.

:mod:`geneflow.evaluation.calibrated` holds the metric definitions. This holds the experiment
they are used in, which is the part with the choices in it.

The shape of it, per cell line:

1. Each held-out perturbation's cells are split in half. One half is the **ground truth**; nothing
   is ever scored against the cells in the other half.
2. Differential expression is computed for each half separately, against *all other perturbed
   cells in the line*. The ground-truth half's statistics give the evaluation weights; the
   duplicate half's p-values give the interpolation weight for the positive control. Keeping them
   apart is what stops the positive control from being built out of the answer.
3. The **negative control** is the mean baseline: the average of the training perturbations' mean
   profiles. The **positive control** is the interpolated duplicate.
4. Every metric is computed for both controls and for each model arm, per perturbation, and the
   **dynamic range fraction** is the per-perturbation ratio between what the metric realises
   between the two controls and what it could realise between the negative control and perfection.

Two things about this that are specific to us rather than to the paper, and both belong in any
write-up of the numbers:

**The ground truth here is half of a perturbation's cells.** Our own depth ladder found the
measurement resolving almost nothing below a few hundred cells per perturbation, and halving makes
that worse. So a DRF near zero on a shallow line is ambiguous between "this metric is blind" and
"this line cannot support any metric", and the two are told apart only by comparing lines of
different depth — which is why :mod:`scripts.run_calibration` runs every line it can rather than
one.

**The reference population for DEG analysis is the other perturbed cells, not the controls.** The
paper's choice, and it is the right one for us for a reason specific to this project: weighting
towards genes that differ from *control* would weight towards the shared perturbation response,
which is precisely the component a constant predictor already captures and the component we have
spent a week discovering we were accidentally rewarding.
"""

from __future__ import annotations

import dataclasses
import zlib
from collections.abc import Mapping, Sequence

import numpy as np

from geneflow.evaluation.calibrated import (
    CONTROL_REFERENCED,
    METRIC_DIRECTION,
    PERTURBED_REFERENCED,
    deg_mask,
    deg_weights,
    dynamic_range_fraction,
    interpolated_duplicate,
    mean_baseline,
    normalized_inverse_rank,
    score_profile,
    technical_duplicate_split,
    welch_degs,
)
from geneflow.evaluation.distributional import (
    DISTRIBUTIONAL_DIRECTION,
    control_variances,
    perfect_reference,
    resampled_control,
    score_population,
)
from geneflow.evaluation.distributional import aggregate as distributional_aggregate
from geneflow.utils.logging import get_logger

logger = get_logger("calibration")

def peak_memory_gb() -> float:
    """Peak resident memory of this process, in GB.

    Logged at each stage of :func:`build_context` rather than left to a job's exit summary. Three
    runs of this measurement were killed by the memory limit before anything was printed, and in
    each case the exit summary gave one number for the whole process — which cannot distinguish
    "the loader is expensive" from "the scoring leaks". A per-stage high-water mark can.
    """
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is kilobytes on Linux and bytes on macOS.
    return peak / (1024**2) if sys.platform != "darwin" else peak / (1024**3)


#: The least cells a perturbation may have and still be evaluated. Below four there is no
#: technical duplicate at all (two cells a side is the minimum for a variance), and the authors
#: discard anything under twelve measured cells before their pipeline starts. Twelve is kept here;
#: the count of perturbations dropped is reported rather than left implicit, because on our
#: shallower lines it is not a rounding detail.
MIN_CELLS = 12


@dataclasses.dataclass(frozen=True)
class PerturbationReference:
    """Everything fixed about one held-out perturbation, before any model is scored."""

    gene: str
    n_cells: int
    truth: np.ndarray
    """Mean profile of the ground-truth half."""
    duplicate: np.ndarray
    """Mean profile of the held-out duplicate half — the idealised positive control."""
    interpolated: np.ndarray
    """The duplicate blended with the mean baseline by DEG evidence."""
    weights: np.ndarray
    """Per-gene evaluation weights, from the ground-truth half's DEG statistics."""
    degs: np.ndarray
    """Boolean mask of the top DEGs, from the ground-truth half."""
    n_significant: int
    """Genes at adjusted p < 0.05 in the ground-truth half. Reported, not used for scoring."""
    truth_cells: np.ndarray | None = None
    """The ground-truth half's CELLS, kept only when distributional metrics are wanted.

    None by default, because keeping them costs the whole held-out population in memory where the
    mean metrics need only one vector per perturbation — that asymmetry is what lets a line with
    eleven thousand perturbations be scored at all.
    """
    duplicate_cells: np.ndarray | None = None
    """The duplicate half's cells: the positive control for the distributional metrics."""


@dataclasses.dataclass(frozen=True)
class CalibratedContext:
    """One cell line's held-out set, with its controls built and ready to score against."""

    line: str
    feature_names: list[str]
    control_mean: np.ndarray
    mean_profile: np.ndarray
    """The mean baseline (negative control), from the training perturbations."""
    perturbations: dict[str, PerturbationReference]
    n_train: int
    n_dropped: int
    _distributional_seed: int = 0
    """Seed for resampling the negative control, so its DRF is reproducible run to run."""
    control_cells: np.ndarray | None = None
    """The line's control cells, kept only when distributional metrics are wanted.

    Needed because every distributional metric is referenced to the control POPULATION, not to its
    mean: a prediction made by resampling control cells has the controls' covariance exactly, and
    nothing short of the cells themselves can show that.
    """

    @property
    def genes(self) -> list[str]:
        return sorted(self.perturbations)

    def truth_profiles(self) -> dict[str, np.ndarray]:
        return {gene: ref.truth for gene, ref in self.perturbations.items()}

    def control_profiles(self) -> dict[str, dict[str, np.ndarray]]:
        """The three reference predictors, each as ``{gene: profile}``.

        ``mean_baseline`` is the negative control. ``control_baseline`` is the control profile,
        which is the negative control for the metrics referenced to the perturbed mean and is
        otherwise reported for its own sake — it is the "predict no change at all" arm.
        ``interpolated_duplicate`` is the positive control.
        """
        genes = self.genes
        return {
            "mean_baseline": {gene: self.mean_profile for gene in genes},
            "control_baseline": {gene: self.control_mean for gene in genes},
            "technical_duplicate": {
                gene: self.perturbations[gene].duplicate for gene in genes
            },
            "interpolated_duplicate": {
                gene: self.perturbations[gene].interpolated for gene in genes
            },
        }

    def score(self, predicted: Mapping[str, np.ndarray]) -> dict[str, dict[str, float]]:
        """Every calibrated metric for one arm, per perturbation.

        Args:
            predicted: ``{gene: profile}`` over (at least) this context's held-out genes.

        Returns:
            ``{gene: {metric: value}}``. Aggregate with :func:`aggregate`, which takes a mean
            while ignoring the ``nan`` a degenerate perturbation produces.
        """
        genes = [gene for gene in self.genes if gene in predicted]
        missing = [gene for gene in self.genes if gene not in predicted]
        if missing:
            raise KeyError(
                f"no prediction for {len(missing)} of this context's held-out genes "
                f"({missing[:5]}). Scoring an arm on a subset silently changes the question it "
                "was asked; restrict the context instead."
            )
        rows: dict[str, dict[str, float]] = {}
        for gene in genes:
            reference = self.perturbations[gene]
            rows[gene] = score_profile(
                np.asarray(predicted[gene], dtype=np.float64),
                reference.truth,
                self.control_mean,
                self.mean_profile,
                reference.weights,
                degs=reference.degs,
            )
        nir = normalized_inverse_rank(
            {gene: np.asarray(predicted[gene], dtype=np.float64) for gene in genes},
            {gene: self.perturbations[gene].truth for gene in genes},
        )
        for gene, value in nir.items():
            rows[gene]["nir"] = value
        return rows

    def drf(
        self,
        positive: str = "interpolated_duplicate",
    ) -> dict[str, dict[str, float]]:
        """Dynamic range fraction per metric, over this context's perturbations.

        The negative control is chosen per metric, because neither candidate works for every one:
        a metric referenced to the perturbed mean is undefined for the mean baseline (its delta is
        identically zero), and a metric referenced to the control mean is undefined for the
        control baseline for the mirror-image reason. This is the authors' handling and it is not
        a free parameter — a single negative control would silently produce ``nan`` for a third of
        the table.

        Returns:
            ``{metric: {"drf_mean": ..., "drf_median": ..., "n": ...,
            "positive": ..., "negative": ...}}``, where the last two are the mean metric value of
            each control, so a DRF can be read against the numbers it came from.
        """
        controls = self.control_profiles()
        if positive not in controls:
            raise ValueError(f"unknown positive control {positive!r}")
        positive_rows = self.score(controls[positive])
        negative_rows = {
            "mean_baseline": self.score(controls["mean_baseline"]),
            "control_baseline": self.score(controls["control_baseline"]),
        }

        out: dict[str, dict[str, float]] = {}
        for metric, (higher_better, perfect) in METRIC_DIRECTION.items():
            if metric in PERTURBED_REFERENCED:
                negative = negative_rows["control_baseline"]
                negative_name = "control_baseline"
            elif metric in CONTROL_REFERENCED:
                negative = negative_rows["mean_baseline"]
                negative_name = "mean_baseline"
            else:
                negative = negative_rows["mean_baseline"]
                negative_name = "mean_baseline"

            values: list[float] = []
            positives: list[float] = []
            negatives: list[float] = []
            for gene in self.genes:
                if metric not in positive_rows[gene] or metric not in negative[gene]:
                    continue
                p_value = positive_rows[gene][metric]
                n_value = negative[gene][metric]
                if not np.isfinite(p_value) or not np.isfinite(n_value):
                    continue
                try:
                    value = dynamic_range_fraction(
                        p_value, n_value, perfect, higher_better
                    )
                except ValueError:
                    # The negative control scored past perfection on this perturbation. That is a
                    # degenerate perturbation rather than a degenerate metric, so it is dropped
                    # and counted, not allowed to abort the line.
                    continue
                if np.isfinite(value):
                    values.append(value)
                    positives.append(p_value)
                    negatives.append(n_value)
            if not values:
                continue
            out[metric] = {
                "drf_mean": float(np.mean(values)),
                "drf_median": float(np.median(values)),
                "n": float(len(values)),
                "positive": float(np.mean(positives)),
                "negative": float(np.mean(negatives)),
                "negative_control": negative_name,
            }
        return out

    # ----------------------------------------------------------------------------------
    # The distributional half: metrics on the SPREAD of a predicted population
    # ----------------------------------------------------------------------------------

    def _require_cells(self) -> None:
        if self.control_cells is None:
            raise ValueError(
                "this context was built without cells; pass keep_cells=True to build_context. "
                "The distributional metrics are computed on populations, and a mean profile "
                "cannot be turned back into one."
            )

    def distributional_populations(self) -> dict[str, dict[str, np.ndarray]]:
        """The reference predictors as POPULATIONS rather than profiles.

        ``technical_duplicate`` is the positive control: the perturbation's other half of real
        cells, which has the right distribution by construction. ``resampled_control`` is the
        negative control: real control cells resampled and shifted to the observed mean, which is
        exactly what every closed-form arm in this project produces and what the Rasmussen lab's
        cell-builder produces. A metric that cannot separate those two is a metric no generative
        model can win on, and that is what the dynamic range below measures.
        """
        self._require_cells()
        rng = np.random.default_rng(self._distributional_seed)
        duplicates: dict[str, np.ndarray] = {}
        resampled: dict[str, np.ndarray] = {}
        for gene in self.genes:
            reference = self.perturbations[gene]
            assert reference.truth_cells is not None  # guarded by _require_cells
            assert reference.duplicate_cells is not None
            duplicates[gene] = reference.duplicate_cells
            shift = reference.truth_cells.mean(axis=0) - self.control_mean
            resampled[gene] = resampled_control(
                self.control_cells, reference.truth_cells.shape[0], shift, rng
            )
        return {"technical_duplicate": duplicates, "resampled_control": resampled}

    def score_distribution(
        self, predicted: Mapping[str, np.ndarray], top_n: int | None = None
    ) -> dict[str, dict[str, float]]:
        """Every distributional metric for one arm, per perturbation.

        ``predicted`` is ``{gene: cells}``, not ``{gene: profile}``. An arm that only produces a
        mean cannot be scored here at all, which is the point: it has not made a claim about the
        distribution, so it gets no credit and no blame for one.
        """
        self._require_cells()
        variances = control_variances(np.asarray(self.control_cells, dtype=np.float64))
        out: dict[str, dict[str, float]] = {}
        for gene in self.genes:
            reference = self.perturbations[gene]
            assert reference.truth_cells is not None
            out[gene] = score_population(
                np.asarray(predicted[gene], dtype=np.float64),
                reference.truth_cells,
                self.control_cells,
                weights=reference.weights,
                top_n=top_n,
                control_variances=variances,
            )
        return out

    def distributional_drf(self, top_n: int | None = None) -> dict[str, dict[str, float]]:
        """Dynamic range fraction for each distributional metric.

        The perfect value is MEASURED per perturbation for the delta metrics rather than read from
        a table — a flawless predictor's delta is ``1 - (what the controls already score)``, which
        is a property of the data. Using 1.0 there understates the range sevenfold; there is a
        test pinning that.
        """
        self._require_cells()
        populations = self.distributional_populations()
        positive_rows = self.score_distribution(populations["technical_duplicate"], top_n)
        negative_rows = self.score_distribution(populations["resampled_control"], top_n)
        # The per-perturbation ceiling, measured once per gene rather than once per (gene,
        # metric). It does not depend on the metric, and recomputing it inside the metric loop
        # scanned the control population three times per perturbation for one answer.
        variances = control_variances(np.asarray(self.control_cells, dtype=np.float64))
        ceiling_rows = {
            gene: perfect_reference(
                self.perturbations[gene].truth_cells,
                self.control_cells,
                weights=self.perturbations[gene].weights,
                top_n=top_n,
                control_variances=variances,
            )
            for gene in self.genes
        }

        out: dict[str, dict[str, float]] = {}
        for metric, (higher_better, tabled) in DISTRIBUTIONAL_DIRECTION.items():
            values: list[float] = []
            positives: list[float] = []
            negatives: list[float] = []
            ceilings: list[float] = []
            for gene in self.genes:
                reference = self.perturbations[gene]
                assert reference.truth_cells is not None
                p_value = positive_rows[gene].get(metric, np.nan)
                n_value = negative_rows[gene].get(metric, np.nan)
                if not np.isfinite(p_value) or not np.isfinite(n_value):
                    continue
                if tabled is None:
                    perfect = ceiling_rows[gene][metric]
                    if not np.isfinite(perfect):
                        continue
                else:
                    perfect = tabled
                try:
                    value = dynamic_range_fraction(
                        p_value, n_value, perfect, higher_better
                    )
                except ValueError:
                    # The negative control scored past perfection, which for a delta metric
                    # measured on half the cells is a real possibility rather than a bug: skip the
                    # perturbation and say how many were skipped, never silently clamp.
                    continue
                if np.isfinite(value):
                    values.append(value)
                    positives.append(p_value)
                    negatives.append(n_value)
                    ceilings.append(perfect)
            if not values:
                continue
            out[metric] = {
                "drf_mean": float(np.mean(values)),
                "drf_median": float(np.median(values)),
                "n": float(len(values)),
                "positive": float(np.mean(positives)),
                "negative": float(np.mean(negatives)),
                "perfect": float(np.mean(ceilings)),
                "negative_control": "resampled_control",
            }
        return out

    def _shared_resample(self, gene: str, n_cells: int) -> np.ndarray:
        """Which control rows an arm's population for ``gene`` is built from.

        Deterministic in the gene's NAME rather than in the order the genes happen to be
        iterated, so that every arm draws the SAME control cells for the same perturbation. That
        is the whole point of this function existing: the arms here differ only in the mean they
        predict, so if each drew its own bootstrap the table would show resampling noise and we
        would have no way to tell it from a real difference between arms. With the draw held
        fixed, any difference in the table is attributable to the predicted mean and to nothing
        else — and, as :meth:`score_arm_populations` documents, there is no such difference to
        find.

        ``crc32`` rather than ``hash`` because Python salts string hashes per process, so a
        ``hash``-seeded draw is reproducible within a run and not between runs — exactly the kind
        of almost-reproducible that has cost this project numbers before.
        """
        self._require_cells()
        assert self.control_cells is not None  # guarded above
        seed = [int(self._distributional_seed), int(zlib.crc32(gene.encode()))]
        return np.random.default_rng(seed).integers(
            0, self.control_cells.shape[0], size=n_cells
        )

    def arm_populations(self, profiles: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """One arm's predicted MEAN turned into the population that arm actually emits.

        Every closed-form arm in this project predicts a perturbation by resampling real control
        cells and adding one effect vector — ``geneflow.evaluation.report._populations`` does
        exactly that, and so does the Rasmussen lab's cell-builder. So this is not a stand-in for
        the arms' populations: it IS them, rebuilt here from the profile with the control draw
        held fixed across arms.

        The shift is ``profile - control_mean``: the arm claims a mean, and the population it
        emits is the control cloud moved to that mean. Note what this means and why the next
        method says it out loud — the arm's claim enters the population only through a constant
        added to every cell, and a constant changes no variance, no covariance and no higher
        moment.
        """
        self._require_cells()
        out: dict[str, np.ndarray] = {}
        for gene in self.genes:
            reference = self.perturbations[gene]
            assert reference.truth_cells is not None
            n_cells = reference.truth_cells.shape[0]
            rows = self._shared_resample(gene, n_cells)
            shift = np.asarray(profiles[gene], dtype=np.float64) - self.control_mean
            out[gene] = np.asarray(self.control_cells, dtype=np.float64)[rows] + shift
        return out

    def score_arm_populations(
        self,
        arms: Mapping[str, Mapping[str, np.ndarray]],
        top_n: int | None = None,
    ) -> dict[str, dict[str, float]]:
        """Every arm's profile, scored on the SPREAD metrics, beside the two controls.

        ``arms`` is ``{arm name: {gene: profile}}`` — mean profiles, as every other part of this
        module takes them. Each is expanded by :meth:`arm_populations` and scored by
        :meth:`score_distribution`.

        WHAT THIS TABLE IS FOR, and it is not picking a winner. Expanding a mean through a fixed
        control draw makes every arm's population ``control_rows + constant``. Variance,
        covariance and Sarle's coefficient are all invariant to adding a constant to every cell,
        so every metric in :mod:`geneflow.evaluation.distributional` returns the SAME value for
        every arm, to the last bit, however good or bad its mean is. ``tests/
        test_distributional_arms.py`` pins that: two arms whose predicted means differ by an
        arbitrary vector score identically.

        So the table answers a different and more useful question. It measures how far the whole
        FAMILY of mean-shift arms sits from a real population, by putting it between the two
        controls: ``observed_mean`` is the best any mean-shift arm could ever do (shifted to the
        truth's own mean — the negative control of :meth:`distributional_drf`, rebuilt on the same
        draw) and ``technical_duplicate`` is real cells. An arm cannot beat ``observed_mean`` on
        any of these metrics, and the gap from there to ``technical_duplicate`` is the headroom
        that only a model emitting a genuine population can take. Reporting it is the honest way
        to say "the closed-form arms have nowhere to win here" with a measurement instead of an
        argument.
        """
        self._require_cells()
        rows: dict[str, dict[str, float]] = {}
        for name, profiles in arms.items():
            missing = [gene for gene in self.genes if gene not in profiles]
            if missing:
                raise KeyError(
                    f"{name} has no prediction for {len(missing)} held-out genes ({missing[:5]})"
                )
            rows[name] = distributional_aggregate(
                list(self.score_distribution(self.arm_populations(profiles), top_n).values())
            )

        observed_mean = {
            gene: np.asarray(self.perturbations[gene].truth_cells, dtype=np.float64).mean(axis=0)
            for gene in self.genes
        }
        rows["observed_mean"] = distributional_aggregate(
            list(self.score_distribution(self.arm_populations(observed_mean), top_n).values())
        )
        duplicates = {
            gene: self.perturbations[gene].duplicate_cells for gene in self.genes
        }
        rows["technical_duplicate"] = distributional_aggregate(
            list(self.score_distribution(duplicates, top_n).values())
        )
        return rows


def aggregate(rows: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """Mean of each metric over perturbations, ignoring ``nan``.

    A ``nan`` here means the metric was undefined for that perturbation — a constant delta vector,
    say — not that it scored zero. Averaging it in as zero would reward a degenerate prediction on
    an error metric and punish it on a correlation. The count behind each mean is returned beside
    it as ``n_<metric>``, because a mean over 12 perturbations and a mean over 236 are not the
    same number and the difference has caught us before.
    """
    metrics = sorted({metric for row in rows.values() for metric in row})
    out: dict[str, float] = {}
    for metric in metrics:
        values = [
            float(row[metric])
            for row in rows.values()
            if metric in row and np.isfinite(row[metric])
        ]
        if values:
            out[metric] = float(np.mean(values))
            out[f"n_{metric}"] = float(len(values))
    return out


def _pooled_statistics(
    populations: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Sum, sum of squares and cell count over several populations, without stacking them."""
    if not populations:
        raise ValueError("no perturbed cells to build a reference population from")
    width = populations[0].shape[1]
    total = np.zeros(width, dtype=np.float64)
    squares = np.zeros(width, dtype=np.float64)
    count = 0
    for cells in populations:
        block = np.asarray(cells, dtype=np.float64)
        if block.shape[1] != width:
            raise ValueError(f"populations disagree on width: {block.shape[1]} vs {width}")
        total += block.sum(axis=0)
        squares += (block**2).sum(axis=0)
        count += block.shape[0]
    return total, squares, count


def _rest_statistics(
    total: np.ndarray, squares: np.ndarray, count: int, group: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """The reference population with one perturbation's cells removed.

    Subtracting rather than recomputing is what makes this affordable: the alternative is one pass
    over every other perturbation's cells per perturbation, which is quadratic. The arithmetic is
    exact in float64 at our cell counts; the variance is clipped at zero because catastrophic
    cancellation can otherwise produce a tiny negative where a gene is near-constant.
    """
    group = np.asarray(group, dtype=np.float64)
    rest_n = count - group.shape[0]
    if rest_n < 2:
        raise ValueError(
            "removing this perturbation leaves fewer than two reference cells; the line has too "
            "few perturbations for a vs-rest DEG analysis"
        )
    rest_sum = total - group.sum(axis=0)
    rest_sq = squares - (group**2).sum(axis=0)
    rest_mean = rest_sum / rest_n
    rest_var = np.maximum(rest_sq / rest_n - rest_mean**2, 0.0) * (rest_n / (rest_n - 1))
    return rest_mean, rest_var, rest_n


def build_context(
    line: str,
    held_out: Mapping[str, np.ndarray],
    training_profiles: Mapping[str, np.ndarray],
    control: np.ndarray,
    feature_names: Sequence[str],
    reference: Sequence[np.ndarray] | None = None,
    seed: int = 0,
    min_cells: int = MIN_CELLS,
    keep_cells: bool = False,
) -> CalibratedContext:
    """Build the controls for one cell line's held-out set.

    Args:
        line: The cell line, for logging and for the record.
        held_out: ``{gene: cells}`` for the perturbations being predicted, ``(n_cells, n_genes)``
            each. These are split in half here; the caller must not have split them already.
        training_profiles: ``{gene: mean profile}`` for the training perturbations. Only their
            means are needed, which is what lets the negative control be built from a line with
            eleven thousand perturbations without holding their cells.
        control: The line's control cells.
        feature_names: Gene names, length ``n_genes``.
        reference: Populations forming the vs-rest reference for DEG analysis. Defaults to the
            held-out populations themselves. Pass the line's full perturbed set where it is
            available — with a few dozen held-out perturbations as the only reference, "different
            from the other perturbations" is a much weaker statement than the paper intends, and
            the weights get noisier accordingly.
        seed: Seeds the half split. The same seed gives the same halves, which matters: two arms
            compared on different halves are not comparable.
        min_cells: Perturbations with fewer cells are dropped and counted.

    Returns:
        A :class:`CalibratedContext` ready to score arms against.
    """
    control = np.asarray(control, dtype=np.float64)
    if control.ndim != 2:
        raise ValueError("control must be 2-D (n_cells, n_genes)")
    width = control.shape[1]
    if len(feature_names) != width:
        raise ValueError(f"{len(feature_names)} feature names for {width} genes")
    if not training_profiles:
        raise ValueError(
            "the negative control is the mean of the training perturbations and there are none"
        )

    negative = mean_baseline(list(training_profiles.values()))
    if negative.shape != (width,):
        raise ValueError(
            f"training profiles are {negative.shape[0]} genes wide, control is {width}"
        )

    reference_populations = (
        [np.asarray(c) for c in reference]
        if reference is not None
        else [np.asarray(c) for c in held_out.values()]
    )
    logger.info(
        "%s: %d held-out populations, %d reference populations, control %s, peak %.1f GB",
        line,
        len(held_out),
        len(reference_populations),
        control.shape,
        peak_memory_gb(),
    )
    total, squares, count = _pooled_statistics(reference_populations)
    logger.info(
        "%s: reference population is %d cells over %d genes, peak %.1f GB",
        line,
        count,
        width,
        peak_memory_gb(),
    )

    rng = np.random.default_rng(seed)
    perturbations: dict[str, PerturbationReference] = {}
    dropped = 0
    for position, gene in enumerate(sorted(held_out)):
        if position % 20 == 0:
            logger.info(
                "%s: perturbation %d of %d, peak %.1f GB",
                line,
                position,
                len(held_out),
                peak_memory_gb(),
            )
        cells = np.asarray(held_out[gene], dtype=np.float64)
        if cells.ndim != 2 or cells.shape[1] != width:
            raise ValueError(f"{gene}: cells are {cells.shape}, expected (n, {width})")
        if cells.shape[0] < min_cells:
            dropped += 1
            continue
        truth_index, duplicate_index = technical_duplicate_split(cells.shape[0], rng)
        truth_cells = cells[truth_index]
        duplicate_cells = cells[duplicate_index]

        # The reference excludes BOTH halves of this perturbation. Leaving the duplicate half in
        # would put the thing being tested into the population it is tested against, which both
        # shrinks the statistic and leaks across the halves.
        rest_mean, rest_var, rest_n = _rest_statistics(total, squares, count, cells)

        truth_scores, truth_pvalues = welch_degs(truth_cells, rest_mean, rest_var, rest_n)
        _, duplicate_pvalues = welch_degs(duplicate_cells, rest_mean, rest_var, rest_n)

        weights = deg_weights(truth_scores)
        if weights.sum() <= 0:
            dropped += 1
            continue
        duplicate_profile = duplicate_cells.mean(axis=0)
        perturbations[gene] = PerturbationReference(
            gene=gene,
            n_cells=int(cells.shape[0]),
            truth=truth_cells.mean(axis=0),
            duplicate=duplicate_profile,
            interpolated=interpolated_duplicate(
                duplicate_profile, negative, duplicate_pvalues
            ),
            weights=weights,
            degs=deg_mask(truth_pvalues),
            n_significant=int(np.sum(truth_pvalues < 0.05)),
            truth_cells=truth_cells if keep_cells else None,
            duplicate_cells=duplicate_cells if keep_cells else None,
        )

    if len(perturbations) < 2:
        raise ValueError(
            f"{line}: only {len(perturbations)} perturbations survived the {min_cells}-cell "
            f"floor ({dropped} dropped). NIR and DRF both need at least two."
        )
    logger.info(
        "%s: %d held-out perturbations (%d dropped), %d training rows, median %d cells, "
        "median %d significant genes",
        line,
        len(perturbations),
        dropped,
        len(training_profiles),
        int(np.median([p.n_cells for p in perturbations.values()])),
        int(np.median([p.n_significant for p in perturbations.values()])),
    )
    return CalibratedContext(
        line=line,
        feature_names=list(feature_names),
        control_mean=control.mean(axis=0),
        mean_profile=negative,
        perturbations=perturbations,
        n_train=len(training_profiles),
        n_dropped=dropped,
        control_cells=np.asarray(control, dtype=np.float64) if keep_cells else None,
    )
