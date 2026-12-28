"""Turn per-group sums into within-batch effects, and write the npz the arms read.

This is the half of ``scripts/build_effects.py`` that does not care where the cells came from.
The streaming h5ad builder reaches it after accumulating sums per (target, batch) group; the
X-Atlas converter reaches it after accumulating the same sums out of parquet, because writing the
cells first would cost about 115 GB a line at four hundred cells a perturbation while the arms
only ever see one mean vector per perturbation.

Keeping it in one place is not tidiness. The differencing rule -- a batch with perturbed cells but
no controls is SKIPPED rather than differenced against a pooled control mean -- and the halves
rule -- each half of a perturbation is differenced against the matching half of its own batch's
controls -- are the two things this project has got wrong most often, and two implementations of
them would drift.
"""

from __future__ import annotations

import numpy as np

from geneflow.utils.logging import get_logger

logger = get_logger("effects")


def write_effects_npz(
    *,
    sums: np.ndarray,
    counts: np.ndarray,
    fine_counts: np.ndarray,
    group_target: np.ndarray,
    group_batch: np.ndarray,
    genes: list[str],
    control_label: str,
    out: str,
    halves: bool = False,
    min_cells: int = 1,
    target_col: str = "target",
) -> int:
    """Write effects for every target that has a batch carrying both its cells and controls.

    ``sums`` is summed expression per group and ``counts`` the cells behind each, both indexed by
    the same group order as ``group_target`` and ``group_batch``. With ``halves`` the rows of
    ``sums`` are the FINE groups -- group 0 half 0, group 0 half 1, group 1 half 0 -- so there are
    twice as many as ``counts`` has, and ``fine_counts`` matches ``sums``. Without it the two
    coincide. Returns 0, so a caller can use it as its exit status.
    """
    n_groups = len(counts)
    fine_means = sums / np.maximum(fine_counts, 1.0)[:, None]
    if halves:
        # Fold the halves back together for the main effect, so the pooled answer is identical to
        # the one computed without --halves rather than merely close to it.
        means = (sums.reshape(n_groups, 2, -1).sum(axis=1)) / np.maximum(counts, 1.0)[:, None]
        half_means = [fine_means[0::2], fine_means[1::2]]
        half_counts = [fine_counts[0::2], fine_counts[1::2]]
    else:
        means = fine_means
        half_means = []
        half_counts = []

    # Effects, differenced within batch: a batch with perturbed cells but no controls is skipped
    # rather than differenced against a pooled control mean, which is the confound this avoids.
    is_control = group_target == control_label
    control_by_batch = {
        batch: means[i]
        for i, batch in enumerate(group_batch)
        if is_control[i] and counts[i] >= min_cells
    }
    logger.info(
        "controls in %d of %d batches", len(control_by_batch), len(np.unique(group_batch))
    )
    if not control_by_batch:
        # Fail on the actual cause. Without this the run died further down complaining that no
        # target had a batch carrying both its cells and controls, which reads as a batching
        # problem when it is really a label that matches nothing -- two jobs were spent on that.
        nearest = sorted(
            {t for t in group_target if t.lower().startswith(control_label[:3].lower())}
        )
        raise SystemExit(
            f"no cell has target {control_label!r}, so there are no controls to difference "
            f"against. This file's {target_col} holds {len(set(group_target))} values"
            + (f"; ones with a similar prefix: {nearest[:6]}" if nearest else "")
            + ". Read the control label out of the file rather than assuming it."
        )

    effects: dict[str, np.ndarray] = {}
    cells_behind: dict[str, int] = {}
    batches_behind: dict[str, int] = {}
    for target in sorted(set(group_target) - {control_label}):
        rows = np.flatnonzero((group_target == target) & (counts >= min_cells))
        usable = [i for i in rows if group_batch[i] in control_by_batch]
        if not usable:
            continue
        effects[target] = np.mean(
            [means[i] - control_by_batch[group_batch[i]] for i in usable], axis=0
        ).astype(np.float32)
        cells_behind[target] = int(counts[usable].sum())
        batches_behind[target] = len(usable)

    if not effects:
        raise SystemExit("no target had a batch carrying both its cells and controls")

    names = sorted(effects)
    behind = np.asarray([cells_behind[t] for t in names])
    print(f"\n{len(names)} targets with effects")
    print(
        f"cells behind each effect: median {int(np.median(behind))}, "
        f"min {behind.min()}, max {behind.max()}, {int(behind.sum())} used in total"
    )
    per_batch = np.asarray([batches_behind[t] for t in names])
    print(
        f"batches behind each effect: median {int(np.median(per_batch))}, "
        f"min {per_batch.min()}, max {per_batch.max()}"
    )

    extra: dict[str, np.ndarray] = {}
    if halves:
        for which, (hmeans, hcounts) in enumerate(zip(half_means, half_counts, strict=True)):
            control_half = {
                batch: hmeans[i]
                for i, batch in enumerate(group_batch)
                if is_control[i] and hcounts[i] >= 1
            }
            rows = []
            for target in names:
                usable = [
                    i
                    for i in np.flatnonzero((group_target == target) & (hcounts >= 1))
                    if group_batch[i] in control_half
                ]
                rows.append(
                    np.mean([hmeans[i] - control_half[group_batch[i]] for i in usable], axis=0)
                    if usable
                    else np.full(len(genes), np.nan)
                )
            extra[f"effects_half{which}"] = np.asarray(rows, dtype=np.float32)
        usable_both = np.isfinite(extra["effects_half0"]).all(axis=1) & np.isfinite(
            extra["effects_half1"]
        ).all(axis=1)
        print(f"both halves measurable for {int(usable_both.sum())} of {len(names)} targets")

    # The control profile itself, averaged over the batches that carry controls. Without it a
    # consumer can only reconstruct effects, and the metric then sees no baseline expression --
    # which is a DIFFERENT quantity from the one the cell-based pipeline scores, not the same
    # quantity measured better. Storing it lets the two be compared on purpose.
    control_profile = np.mean(list(control_by_batch.values()), axis=0).astype(np.float32)

    np.savez_compressed(
        out,
        **extra,
        control_mean=control_profile,
        effects=np.stack([effects[t] for t in names]),
        targets=np.asarray(names),
        genes=np.asarray(genes),
        n_cells=behind,
        n_batches=per_batch,
    )
    logger.info("wrote %s", out)
    return 0


class BatchwiseEffects:
    """Accumulate the same effects one batch at a time, holding no per-group matrix.

    ``write_effects_npz`` needs one row of sums per (target, batch) group, which is fine for a
    dataset where a perturbation lives in one batch. X-Atlas is not that dataset: each target's
    cells are spread over a median of 80 of the 109 batches, giving 1,369,744 groups on HCT116
    alone -- 44 GB of sums at the 4,000-gene panel and 423 GB over the full gene axis.

    The way out is that each X-Atlas parquet file IS one batch, so a batch can be reduced and
    thrown away before the next is read. Within a batch this holds sums per target; at
    ``finish_batch`` it forms that batch's control mean, subtracts it from each target's mean, and
    adds the difference into one running row per target. Memory is then one row per target rather
    than one per target per batch.

    The rule is identical to ``write_effects_npz``: a target's effect is the mean over the batches
    carrying both its cells and controls of (its mean in that batch - the control mean in that
    batch), and a batch with no controls contributes nothing rather than being pooled. Identical is
    a claim worth testing rather than asserting, so ``tests/test_effects_module.py`` runs both over
    the same cells and requires the same numbers.
    """

    def __init__(
        self,
        *,
        n_genes: int,
        control_label: str,
        halves: bool = False,
        min_cells: int = 1,
        dtype: type = np.float32,
    ) -> None:
        self.n_genes = n_genes
        self.control_label = control_label
        self.halves = halves
        self.min_cells = min_cells
        self.dtype = dtype
        self._batch: dict[str, np.ndarray] = {}
        self._batch_counts: dict[str, int] = {}
        self._seen: dict[str, int] = {}
        self.totals: dict[str, np.ndarray] = {}
        self.half_totals: list[dict[str, np.ndarray]] = [{}, {}]
        self.batches: dict[str, int] = {}
        self.half_batches: list[dict[str, int]] = [{}, {}]
        self.cells: dict[str, int] = {}
        self.control_means: list[np.ndarray] = []

    def add(self, target: str, row: np.ndarray) -> None:
        """Add one cell. Halves alternate by arrival within a target, as position does elsewhere."""
        slot = self._batch.get(target)
        if slot is None:
            slot = np.zeros((2, self.n_genes), dtype=np.float64)
            self._batch[target] = slot
            self._batch_counts[target] = 0
            self._seen[target] = 0
        half = self._seen[target] % 2 if self.halves else 0
        slot[half] += row
        self._batch_counts[target] += 1
        self._seen[target] += 1

    def finish_batch(self) -> bool:
        """Reduce the batch just read. Returns whether it carried usable controls."""
        counts = self._batch_counts
        control = self._batch.get(self.control_label)
        usable = control is not None and counts.get(self.control_label, 0) >= self.min_cells
        if usable:
            n = counts[self.control_label]
            control_mean = control.sum(axis=0) / n
            self.control_means.append(control_mean.astype(np.float32))
            half_control = [
                control[0] / max((n + 1) // 2, 1),
                control[1] / max(n // 2, 1),
            ]
            for target, sums in self._batch.items():
                if target == self.control_label or counts[target] < self.min_cells:
                    continue
                mean = sums.sum(axis=0) / counts[target]
                if target not in self.totals:
                    self.totals[target] = np.zeros(self.n_genes, dtype=self.dtype)
                    self.batches[target] = 0
                    self.cells[target] = 0
                self.totals[target] += (mean - control_mean).astype(self.dtype)
                self.batches[target] += 1
                self.cells[target] += counts[target]
                if self.halves:
                    for which in (0, 1):
                        got = (counts[target] + 1) // 2 if which == 0 else counts[target] // 2
                        if got < 1 or (which == 0 and n < 1) or (which == 1 and n // 2 < 1):
                            continue
                        store = self.half_totals[which]
                        if target not in store:
                            store[target] = np.zeros(self.n_genes, dtype=self.dtype)
                            self.half_batches[which][target] = 0
                        store[target] += (sums[which] / got - half_control[which]).astype(
                            self.dtype
                        )
                        self.half_batches[which][target] += 1
        self._batch = {}
        self._batch_counts = {}
        self._seen = {}
        return usable

    def write(self, out: str, genes: list[str]) -> int:
        """Write the same npz ``write_effects_npz`` writes."""
        if self._batch:
            raise RuntimeError("finish_batch was not called for the last batch")
        names = sorted(t for t, n in self.batches.items() if n)
        if not names:
            raise SystemExit("no target had a batch carrying both its cells and controls")
        effects = np.stack(
            [(self.totals[t] / self.batches[t]).astype(np.float32) for t in names]
        )
        behind = np.asarray([self.cells[t] for t in names])
        per_batch = np.asarray([self.batches[t] for t in names])
        print(f"\n{len(names)} targets with effects")
        print(
            f"cells behind each effect: median {int(np.median(behind))}, "
            f"min {behind.min()}, max {behind.max()}, {int(behind.sum())} used in total"
        )
        print(
            f"batches behind each effect: median {int(np.median(per_batch))}, "
            f"min {per_batch.min()}, max {per_batch.max()}"
        )
        extra: dict[str, np.ndarray] = {}
        if self.halves:
            for which in (0, 1):
                rows = []
                for target in names:
                    n = self.half_batches[which].get(target, 0)
                    rows.append(
                        (self.half_totals[which][target] / n).astype(np.float32)
                        if n
                        else np.full(len(genes), np.nan, dtype=np.float32)
                    )
                extra[f"effects_half{which}"] = np.stack(rows)
            both = np.isfinite(extra["effects_half0"]).all(axis=1) & np.isfinite(
                extra["effects_half1"]
            ).all(axis=1)
            print(f"both halves measurable for {int(both.sum())} of {len(names)} targets")
        np.savez_compressed(
            out,
            **extra,
            control_mean=np.mean(self.control_means, axis=0).astype(np.float32),
            effects=effects,
            targets=np.asarray(names),
            genes=np.asarray(genes),
            n_cells=behind,
            n_batches=per_batch,
        )
        logger.info("wrote %s", out)
        return 0
