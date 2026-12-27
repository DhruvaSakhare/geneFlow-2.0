"""Splitting strategies.

Two, because the project has two datasets that ask different questions:

* :class:`ContextHeldOutSplit` — leave one whole **cell line** out, for the seven-line
  Perturb-seq collection. This is the challenge's question: an unseen cellular context. With
  only seven lines it is also the protocol that measures how transfer scales with donor lines.
* :class:`HeldOutPerturbationSplit` — hold out **perturbations** within one context, for
  KOLF2.1J, which is a single iPSC line and so has no second context to hold out. The question
  becomes generalisation to an unseen perturbation in a context the model knows well.

They are different claims and they stay different types. Neither splits on cells: cells of the
same held-out unit must never appear on both sides.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass
class SplitSpec:
    """A concrete train / validation / test assignment.

    Attributes:
        train_lines: Cell lines used for training.
        val_lines: Cell lines used for early stopping and model selection.
        test_lines: Held-out cell lines, never seen in any form during training.
        held_out_genes: Target genes held out within the training lines, if any. Used to check
            generalisation to unseen perturbations as well as unseen contexts.
    """

    train_lines: list[str]
    val_lines: list[str]
    test_lines: list[str]
    held_out_genes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        overlap = (set(self.train_lines) | set(self.val_lines)) & set(self.test_lines)
        if overlap:
            raise ValueError(f"test lines leak into train/val: {sorted(overlap)}")


class ContextHeldOutSplit:
    """Leave-one-cell-line-out splits over the available lines.

    Args:
        cell_lines: All lines present in the data.
        n_val_lines: How many training lines to set aside for validation in each fold.
        seed: Seed for choosing the validation lines.
    """

    def __init__(self, cell_lines: list[str], n_val_lines: int = 1, seed: int = 0) -> None:
        self.cell_lines = list(cell_lines)
        self.n_val_lines = n_val_lines
        self.seed = seed

    def folds(self) -> list[SplitSpec]:
        """One :class:`SplitSpec` per held-out line.

        The validation lines are drawn from the remaining training lines, deterministically from
        the seed but *rotated* per fold, so the same line is not the validation set every time —
        with seven lines, a fixed validation line would mean one line never contributes a
        gradient and the measured transfer quietly depends on which line that was.
        """
        if len(self.cell_lines) < 2:
            raise ValueError(
                f"leave-one-line-out needs at least two lines, got {self.cell_lines}"
            )
        lines = sorted(self.cell_lines)
        if self.n_val_lines >= len(lines) - 1:
            raise ValueError(
                f"{self.n_val_lines} validation lines leaves nothing to train on from "
                f"{len(lines)} lines"
            )

        folds: list[SplitSpec] = []
        for i, test_line in enumerate(lines):
            remaining = [line for line in lines if line != test_line]
            order = list(remaining)
            random.Random(self.seed).shuffle(order)
            # Rotate by the fold index so validation duty moves around the lines.
            rotated = order[i % len(order) :] + order[: i % len(order)]
            val = sorted(rotated[: self.n_val_lines])
            folds.append(
                SplitSpec(
                    train_lines=sorted(set(remaining) - set(val)),
                    val_lines=val,
                    test_lines=[test_line],
                )
            )
        return folds

    def donor_scaling_folds(self, test_line: str) -> list[SplitSpec]:
        """Splits with 1, 2, ... donor lines for a fixed held-out line.

        This reproduces the poster's finding that prediction improves steadily with every
        additional donor line, and says how far that curve is from saturating.

        The donors accumulate in one fixed random order rather than being re-drawn per size, so
        the curve measures *adding* a line rather than the luck of which subset was chosen: every
        point on it contains the previous point's lines. Validation is held at ``n_val_lines``
        throughout, so the smallest point still has a line to early-stop on and the curve is not
        confounded by the model-selection protocol changing along it.
        """
        if test_line not in self.cell_lines:
            raise ValueError(f"{test_line!r} is not one of {sorted(self.cell_lines)}")
        remaining = sorted(line for line in self.cell_lines if line != test_line)
        if len(remaining) <= self.n_val_lines:
            raise ValueError(
                f"only {len(remaining)} line(s) besides {test_line!r}, which is not enough for "
                f"{self.n_val_lines} validation line(s) and a donor"
            )

        order = list(remaining)
        random.Random(self.seed).shuffle(order)
        val = sorted(order[: self.n_val_lines])
        donors = order[self.n_val_lines :]
        return [
            SplitSpec(
                train_lines=sorted(donors[: n + 1]),
                val_lines=val,
                test_lines=[test_line],
            )
            for n in range(len(donors))
        ]


@dataclass
class PerturbationSplitSpec:
    """A split over perturbations within a single cell context.

    The seven-line setup holds out a whole context. A single-line dataset like KOLF2.1J cannot:
    there is only one context, so the question it answers is the other one — generalisation to an
    **unseen perturbation** in a context the model knows well. Both are worth measuring and they
    are not the same claim, so they get different types rather than one type with a flag.

    Attributes:
        cell_line: The one context this split lives in.
        train_perturbations: Target genes used for training.
        val_perturbations: Target genes for early stopping and model selection.
        test_perturbations: Target genes never seen during training.
    """

    cell_line: str
    train_perturbations: list[str]
    val_perturbations: list[str]
    test_perturbations: list[str]

    def __post_init__(self) -> None:
        train, val, test = (
            set(self.train_perturbations),
            set(self.val_perturbations),
            set(self.test_perturbations),
        )
        for name, left, right in (
            ("train/val", train, val),
            ("train/test", train, test),
            ("val/test", val, test),
        ):
            overlap = left & right
            if overlap:
                raise ValueError(f"{name} perturbations overlap: {sorted(overlap)[:5]}")

    @property
    def n_perturbations(self) -> int:
        return (
            len(self.train_perturbations)
            + len(self.val_perturbations)
            + len(self.test_perturbations)
        )


class HeldOutPerturbationSplit:
    """Random held-out perturbations within one context.

    For KOLF2.1J, which is a single iPSC line. Splitting is on the target gene, never on cells:
    cells of the same perturbation must not land on both sides, or the model has seen the answer.

    Args:
        perturbations: Target genes available, excluding the non-targeting controls, which are
            needed by every split and so belong to none of them.
        val_fraction: Share held out for model selection.
        test_fraction: Share held out for the final numbers.
        seed: Shuffle seed. Fixed across ablation runs, like the cell-line folds.
        held_out: Target genes to put on the test side by name, instead of drawing it at random.
            This is how the interesting version of the question gets asked: the 303 usable
            KOLF2.1J perturbations that none of the seven pretraining lines covers go here, and
            the rest are trained on, so the held-out side measures transfer to a gene the model
            has never seen perturbed anywhere, not merely one it did not see in this stage. Names
            not in ``perturbations`` are refused rather than ignored, since a typo would
            otherwise quietly shrink the test set. ``test_fraction`` is then unused.
    """

    def __init__(
        self,
        perturbations: Sequence[str],
        val_fraction: float = 0.1,
        test_fraction: float = 0.1,
        seed: int = 0,
        held_out: Sequence[str] | None = None,
    ) -> None:
        self.held_out = sorted(set(held_out or ()))
        if not self.held_out and not 0.0 < val_fraction + test_fraction < 1.0:
            raise ValueError(
                f"val + test fractions must leave something to train on, got "
                f"{val_fraction} + {test_fraction}"
            )
        if self.held_out and not 0.0 < val_fraction < 1.0:
            raise ValueError(f"val_fraction must leave something to train on, got {val_fraction}")
        self.perturbations = sorted(set(perturbations))
        if len(self.perturbations) < 3:
            raise ValueError("need at least three perturbations to split")
        missing = [gene for gene in self.held_out if gene not in set(self.perturbations)]
        if missing:
            raise ValueError(
                f"{len(missing)} held-out perturbations are not in the available set, e.g. "
                f"{missing[:5]}"
            )
        if self.held_out and len(self.held_out) >= len(self.perturbations) - 1:
            raise ValueError(
                f"{len(self.held_out)} of {len(self.perturbations)} perturbations are held out; "
                "nothing would be left to train on"
            )
        self.val_fraction = val_fraction
        self.test_fraction = test_fraction
        self.seed = seed

    def split(self, cell_line: str) -> PerturbationSplitSpec:
        """Produce the split. Deterministic given the seed."""
        if self.held_out:
            rest = [gene for gene in self.perturbations if gene not in set(self.held_out)]
            random.Random(self.seed).shuffle(rest)
            n_val = max(1, round(len(rest) * self.val_fraction))
            return PerturbationSplitSpec(
                cell_line=cell_line,
                test_perturbations=list(self.held_out),
                val_perturbations=sorted(rest[:n_val]),
                train_perturbations=sorted(rest[n_val:]),
            )

        shuffled = list(self.perturbations)
        random.Random(self.seed).shuffle(shuffled)

        n = len(shuffled)
        n_test = max(1, round(n * self.test_fraction))
        n_val = max(1, round(n * self.val_fraction))
        return PerturbationSplitSpec(
            cell_line=cell_line,
            test_perturbations=sorted(shuffled[:n_test]),
            val_perturbations=sorted(shuffled[n_test : n_test + n_val]),
            train_perturbations=sorted(shuffled[n_test + n_val :]),
        )

    def folds(self, cell_line: str, n_folds: int = 5) -> list[PerturbationSplitSpec]:
        """``n_folds`` disjoint test sets over the same perturbations, for cross-validation.

        One split of 1,332 perturbations gives a test set of ~133, which is a noisy number to
        rest a conclusion on. Folds let the whole set take a turn as the held-out side.
        """
        if n_folds < 2:
            raise ValueError(f"n_folds must be at least 2, got {n_folds}")
        shuffled = list(self.perturbations)
        random.Random(self.seed).shuffle(shuffled)

        chunks = [shuffled[i::n_folds] for i in range(n_folds)]
        splits = []
        for i, test in enumerate(chunks):
            rest = [p for j, chunk in enumerate(chunks) if j != i for p in chunk]
            n_val = max(1, round(len(rest) * self.val_fraction))
            splits.append(
                PerturbationSplitSpec(
                    cell_line=cell_line,
                    test_perturbations=sorted(test),
                    val_perturbations=sorted(rest[:n_val]),
                    train_perturbations=sorted(rest[n_val:]),
                )
            )
        return splits
