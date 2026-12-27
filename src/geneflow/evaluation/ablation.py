"""The ablation sweep: what each conditioning layer is actually worth.

The plan, in order:

1. **Train the full model**, every conditioning layer on, over all seven held-out-line folds.
2. **Remove one layer at a time** and retrain, on the same data and the same folds, so the
   comparison is like for like.

Why retraining rather than masking a token at evaluation time. Masking is cheap and it is in
here as a screen (:func:`screen_by_masking`), but a masked token is an input the trained model
never saw, so part of the drop it shows is distribution shift rather than lost information. Only
a model trained without the layer says what a model without the layer can do.

And attention weights, which this architecture gives away for free, are a readout and not an
attribution: they say where the model looked, not how much the answer depended on it. They are
useful for ordering the layers before spending cluster time, and they do not belong in the
results table as evidence of contribution.

Leave-one-out is the design here, following the full model, so each number answers "what is lost
without this layer". Note what that does and does not measure: where layers are redundant — and
SPACE, the GNN, GO and DepMap all read overlapping biology — leaving one out understates it,
because the others cover the gap. :func:`add_one_in_plan` is provided for the complementary
reading.

Nothing in this module trains anything. It builds the run specifications, keeps the seeds and
splits identical across runs, and collects the results into a table.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

FULL = "full"
NONE = "none"


@dataclass(frozen=True)
class RunSpec:
    """One training run in the sweep: a layer set crossed with a fold.

    Attributes:
        run_id: Stable identifier, also the checkpoint directory name.
        layers: Conditioning layers enabled for this run, in canonical order.
        held_out_line: The cell line held out as the unseen context.
        seed: Random seed. Identical across layer sets for the same fold, so a difference
            between two runs is the layer and not the seed.
        label: Which arm of the sweep this is: ``"full"`` for the complete model, otherwise the
            layer that was removed (or added).
    """

    run_id: str
    layers: tuple[str, ...]
    held_out_line: str
    seed: int
    label: str

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "layers": list(self.layers),
            "held_out_line": self.held_out_line,
            "seed": self.seed,
            "label": self.label,
        }

    def cli_args(self, config: str | Path, checkpoint_root: str | Path) -> list[str]:
        """The exact ``geneflow`` arguments for this run.

        ``--seed`` is an option of ``geneflow`` itself, so it goes before the subcommand.
        """
        return [
            "--seed",
            str(self.seed),
            "train",
            "--config",
            str(config),
            "--held-out-line",
            self.held_out_line,
            "--layers",
            *self.layers,
            "--checkpoint-dir",
            str(Path(checkpoint_root) / self.run_id),
        ]


@dataclass
class AblationPlan:
    """The full sweep: which runs to train, in which order.

    Args:
        layers: Every conditioning layer, in canonical order.
        cell_lines: The folds — one run per held-out line per layer set.
        seed: Base seed. Each fold gets ``seed + fold_index``, shared across layer sets.
        mode: ``"leave_one_out"`` (the plan), ``"add_one_in"``, or ``"both"``.
    """

    layers: Sequence[str]
    cell_lines: Sequence[str]
    seed: int = 0
    mode: str = "leave_one_out"

    def __post_init__(self) -> None:
        if not self.layers:
            raise ValueError("an ablation needs at least one conditioning layer")
        if len(set(self.layers)) != len(self.layers):
            raise ValueError(f"duplicate layers: {list(self.layers)}")
        if not self.cell_lines:
            raise ValueError("an ablation needs at least one fold")
        if self.mode not in {"leave_one_out", "add_one_in", "both"}:
            raise ValueError(f"unknown ablation mode {self.mode!r}")

    def seed_for(self, held_out_line: str) -> int:
        """Seed for a fold. The same for every layer set, which is the point."""
        return self.seed + list(self.cell_lines).index(held_out_line)

    def full_runs(self) -> list[RunSpec]:
        """Step one: the complete model on every fold."""
        return [
            RunSpec(
                run_id=f"{FULL}__{line}",
                layers=tuple(self.layers),
                held_out_line=line,
                seed=self.seed_for(line),
                label=FULL,
            )
            for line in self.cell_lines
        ]

    def leave_one_out_runs(self) -> list[RunSpec]:
        """Step two: drop one layer, retrain, same folds and seeds."""
        runs = []
        for dropped, line in itertools.product(self.layers, self.cell_lines):
            remaining = tuple(layer for layer in self.layers if layer != dropped)
            runs.append(
                RunSpec(
                    run_id=f"minus_{dropped}__{line}",
                    layers=remaining,
                    held_out_line=line,
                    seed=self.seed_for(line),
                    label=dropped,
                )
            )
        return runs

    def add_one_in_runs(self) -> list[RunSpec]:
        """The complementary reading: each layer alone, against no conditioning at all."""
        runs = [
            RunSpec(
                run_id=f"{NONE}__{line}",
                layers=(),
                held_out_line=line,
                seed=self.seed_for(line),
                label=NONE,
            )
            for line in self.cell_lines
        ]
        for added, line in itertools.product(self.layers, self.cell_lines):
            runs.append(
                RunSpec(
                    run_id=f"only_{added}__{line}",
                    layers=(added,),
                    held_out_line=line,
                    seed=self.seed_for(line),
                    label=added,
                )
            )
        return runs

    def runs(self) -> list[RunSpec]:
        """Every run, full model first so the sweep can be stopped after step one."""
        runs = self.full_runs()
        if self.mode in {"leave_one_out", "both"}:
            runs += self.leave_one_out_runs()
        if self.mode in {"add_one_in", "both"}:
            runs += self.add_one_in_runs()
        return runs

    def n_runs(self) -> int:
        """How many training jobs this is. Worth looking at before submitting."""
        return len(self.runs())

    def to_jsonl(self, path: str | Path) -> Path:
        """Write the plan, one run per line, as the sweep script's input."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as handle:
            for run in self.runs():
                handle.write(json.dumps(run.to_dict()) + "\n")
        return path

    @classmethod
    def from_config(cls, cfg: dict) -> AblationPlan:
        """Build from the ``ablation`` and ``data`` sections of a config."""
        ablation = cfg.get("ablation", {})
        lines = list(cfg.get("data", {}).get("cell_lines", {}))
        return cls(
            layers=ablation.get("layers", []),
            cell_lines=lines,
            seed=ablation.get("seed", 0),
            mode=ablation.get("mode", "leave_one_out"),
        )


@dataclass
class AblationResults:
    """Metrics collected across the sweep, keyed by run.

    One row per run, so the table survives folds finishing out of order, jobs being resubmitted,
    and the sweep being stopped after step one.
    """

    primary_metric: str
    rows: dict[str, dict[str, float]] = field(default_factory=dict)
    specs: dict[str, RunSpec] = field(default_factory=dict)

    def record(self, spec: RunSpec, metrics: dict[str, float]) -> None:
        """Store one run's metrics."""
        if self.primary_metric not in metrics:
            raise KeyError(
                f"run {spec.run_id} is missing the primary metric {self.primary_metric!r}; "
                f"got {sorted(metrics)}"
            )
        self.rows[spec.run_id] = dict(metrics)
        self.specs[spec.run_id] = spec

    def by_label(self, label: str) -> list[float]:
        """The primary metric across folds for one arm of the sweep."""
        return [
            self.rows[run_id][self.primary_metric]
            for run_id, spec in self.specs.items()
            if spec.label == label
        ]

    def mean(self, label: str) -> float:
        """Fold-averaged primary metric for one arm."""
        values = self.by_label(label)
        if not values:
            raise KeyError(f"no completed runs labelled {label!r}")
        return sum(values) / len(values)

    def contribution(self, layer: str) -> float:
        """What is lost by removing ``layer``: full model minus the model without it.

        Positive means the layer helped. Reported only against folds where **both** arms have
        finished, so a half-complete sweep does not quietly compare different sets of lines.
        """
        paired = self._paired(layer)
        if not paired:
            raise KeyError(f"no fold has both the full model and the run without {layer!r}")
        return sum(full - without for full, without in paired) / len(paired)

    def table(self) -> list[dict[str, object]]:
        """One row per layer, ordered by contribution, for the write-up."""
        labels = {spec.label for spec in self.specs.values()} - {FULL, NONE}
        rows = []
        for layer in sorted(labels):
            paired = self._paired(layer)
            if not paired:
                continue
            rows.append(
                {
                    "layer": layer,
                    "n_folds": len(paired),
                    "full": sum(full for full, _ in paired) / len(paired),
                    "without": sum(without for _, without in paired) / len(paired),
                    "contribution": self.contribution(layer),
                }
            )
        return sorted(rows, key=lambda row: row["contribution"], reverse=True)

    def _paired(self, layer: str) -> list[tuple[float, float]]:
        """``(full, without_layer)`` for every fold where both runs finished."""
        full_by_line = {
            spec.held_out_line: self.rows[run_id][self.primary_metric]
            for run_id, spec in self.specs.items()
            if spec.label == FULL
        }
        paired = []
        for run_id, spec in self.specs.items():
            if spec.label == layer and spec.held_out_line in full_by_line:
                paired.append(
                    (full_by_line[spec.held_out_line], self.rows[run_id][self.primary_metric])
                )
        return paired


def screen_by_masking(attention_by_layer: dict[str, float], layers: Iterable[str]) -> list[str]:
    """Order layers by attention mass, cheapest-first ordering for the sweep.

    This is a screen, not a result. Attention says where the model looked, not how much the
    answer depended on it, so use this to decide which layers to retrain first when cluster time
    is short — never as the reported contribution.

    Returns:
        Layer names, least attended first, so the cheapest things to drop come first.
    """
    return sorted(layers, key=lambda layer: attention_by_layer.get(layer, 0.0))
