"""A frozen, versioned benchmark that every arm reads instead of the raw atlas.

Built once from the raw files, read by every model. Three reasons, in increasing order of
importance:

**Speed.** A closed-form arm's solve takes about ten seconds and the data load costs more than
32 GB and several minutes. One baseline job died in thirty seconds today having done no work at
all, purely loading. A layer grid is dozens of such cells, so paying the load each time is
arithmetic nobody should accept.

**Comparability.** Two arms reading identical bytes are comparable by construction rather than
because someone asserts it. Today's arms were seeded and therefore deterministic, but they were
not consistent: the bilinear predictor built its generator inside ``predict`` and so drew the same
control cells for every gene, while the additive arm advanced one generator across genes and drew
fresh ones. Both reproducible, neither the same. A frozen artefact removes the question.

**Catching the bug class that keeps happening.** Four of the errors found on 2026-12-27 were in
the data-and-scoring path, and every one produced a plausible number: a conditioning token masked
for a whole run, a basis reused across a changed gene axis, effects differenced against controls
pooled over 56 batches, a model with no intercept. An artefact that records exactly what it was
built from, and that refuses a consumer whose configuration differs, makes that class much harder
to reintroduce. The refusal is the point: serving a stale effect matrix would be worse than
serving nothing, because nothing downstream would notice.

It is also a thesis artefact. The benchmark, the splits and the numbers become reproducible
without rerunning a pipeline over 189 GB.

**What is NOT stored**: anything a consumer could compute differently and thereby disagree about.
The effect matrix is stored, not recomputed; the panel is stored, not reselected; the splits are
stored, not re-derived from a seed. Storing an input and recomputing a derived quantity is how
two consumers end up with different numbers from the same artefact.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from geneflow.utils.logging import get_logger

if TYPE_CHECKING:
    from geneflow.models.predictor import PopulationData

logger = get_logger(__name__)

#: Bumped whenever the stored layout changes meaning. A consumer built against an older layout
#: refuses rather than reading fields that have moved.
FORMAT_VERSION = 1

#: The fields that decide what the numbers MEAN. A consumer disagreeing on any of these is asking
#: a different question, so it is refused rather than served. Adding a field here is cheap;
#: leaving one out is how a stale artefact gets read as a fresh one.
SEMANTIC_FIELDS = (
    "format_version",
    "datasets",
    "gene_axis_hash",
    "panel_hash",
    "effect_method",
    "batch_columns",
    "max_cells_per_group",
    "min_cells_per_group",
    "control_label",
    "log1p",
    "target_sum",
    "seed",
)


def _hash_names(names: list[str]) -> str:
    """A stable digest of a gene list, order included.

    Order matters as much as membership: two artefacts over the same genes in different orders
    would index each other's columns wrongly, and the matrices would still have the right shape.
    """
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()[:16]


class PreparedMismatch(RuntimeError):
    """Raised when a consumer's configuration disagrees with the stored artefact.

    Deliberately not a warning. Every silent-wrong-number bug this project has hit would have been
    caught by refusing instead of proceeding, and none would have been caught by a log line.
    """


@dataclass
class PreparedManifest:
    """What an artefact was built from, and what that makes its numbers mean."""

    datasets: list[str]
    gene_axis_hash: str
    panel_hash: str
    effect_method: str
    batch_columns: dict[str, str | None]
    max_cells_per_group: int | None
    min_cells_per_group: int | None
    control_label: str
    log1p: bool
    target_sum: float | None
    seed: int
    format_version: int = FORMAT_VERSION
    built_at: str = ""
    n_genes: int = 0
    n_perturbations: int = 0
    n_contexts: int = 0
    notes: dict[str, Any] = field(default_factory=dict)

    def semantic_subset(self) -> dict[str, Any]:
        """Only the fields that change what the numbers mean."""
        return {name: getattr(self, name) for name in SEMANTIC_FIELDS}

    def check_compatible(self, other: PreparedManifest) -> None:
        """Raise unless ``other`` asks the same question this artefact answers."""
        mine, theirs = self.semantic_subset(), other.semantic_subset()
        differing = {
            name: (mine[name], theirs[name])
            for name in SEMANTIC_FIELDS
            if mine[name] != theirs[name]
        }
        if differing:
            lines = "\n".join(
                f"  {name}: stored {stored!r}, asked for {asked!r}"
                for name, (stored, asked) in sorted(differing.items())
            )
            raise PreparedMismatch(
                "this prepared dataset was built for a different question:\n"
                f"{lines}\n"
                "Rebuild it rather than reading it. A prepared dataset is a cache of a long read, "
                "so rebuilding costs queue time; reading a mismatched one costs a result that "
                "looks right."
            )

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2, sort_keys=True, default=str)

    @classmethod
    def from_json(cls, text: str) -> PreparedManifest:
        payload = json.loads(text)
        known = {k: v for k, v in payload.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def write_prepared(
    directory: str | Path,
    population: PopulationData,
    manifest: PreparedManifest,
    *,
    panel: list[str],
) -> Path:
    """Freeze a population's effects and controls, with the manifest beside them.

    The effect matrix is computed here, once, by whatever method the manifest declares -- so a
    consumer never recomputes it and cannot disagree about it.
    """
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)

    experiments = population.experiments
    if not experiments:
        raise ValueError("refusing to write a prepared dataset with no experiments in it")

    effects = np.stack([population.mean_effect(key) for key in experiments]).astype(np.float32)
    reliability = np.asarray(
        [
            value if (value := population.effect_reliability(key)) is not None else np.nan
            for key in experiments
        ],
        dtype=np.float32,
    )

    np.savez_compressed(
        out / "effects.npz",
        effects=effects,
        reliability=reliability,
        cell_line=np.asarray([key.cell_line for key in experiments]),
        target_gene=np.asarray([key.target_gene for key in experiments]),
        genes=np.asarray(population.feature_names or panel),
        panel=np.asarray(panel),
    )
    # Controls go in their own file: the closed-form arms need them to assemble predicted cells,
    # and they are far larger than the effects, so a consumer that only wants effects can skip
    # reading them.
    np.savez_compressed(
        out / "controls.npz",
        **{line: matrix.astype(np.float32) for line, matrix in population.control.items()},
    )

    manifest.n_genes = len(population.feature_names or panel)
    manifest.n_perturbations = len(experiments)
    manifest.n_contexts = len(population.control)
    (out / "manifest.json").write_text(manifest.to_json())

    logger.info(
        "wrote prepared dataset to %s: %d perturbations over %d contexts on %d genes",
        out,
        manifest.n_perturbations,
        manifest.n_contexts,
        manifest.n_genes,
    )
    return out


def read_prepared(
    directory: str | Path, expect: PreparedManifest | None = None
) -> tuple[PopulationData, PreparedManifest]:
    """Load a frozen dataset, refusing it if ``expect`` asks a different question."""
    from geneflow.models.predictor import ExperimentKey, PopulationData

    out = Path(directory)
    manifest_path = out / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{out} has no manifest.json, so there is no record of what it was built from. "
            "An artefact that cannot say what it means must not be read."
        )
    manifest = PreparedManifest.from_json(manifest_path.read_text())
    if manifest.format_version != FORMAT_VERSION:
        raise PreparedMismatch(
            f"{out} is format version {manifest.format_version}, this code reads "
            f"{FORMAT_VERSION}. Rebuild it."
        )
    if expect is not None:
        manifest.check_compatible(expect)

    with np.load(out / "effects.npz", allow_pickle=False) as handle:
        effects = handle["effects"]
        lines = [str(v) for v in handle["cell_line"]]
        genes_perturbed = [str(v) for v in handle["target_gene"]]
        feature_names = [str(v) for v in handle["genes"]]
        stored_reliability = handle["reliability"]
    with np.load(out / "controls.npz", allow_pickle=False) as handle:
        control = {key: handle[key] for key in handle.files}

    # Stored effects are handed back as a one-cell perturbed population per experiment, so the
    # existing PopulationData interface serves them unchanged. Consumers that want cells read the
    # cell-level artefact instead; this one is the pseudobulk benchmark.
    perturbed = {
        ExperimentKey(line, gene): effects[row][None, :] + control[line].mean(axis=0)[None, :]
        for row, (line, gene) in enumerate(zip(lines, genes_perturbed, strict=True))
    }
    # Reliability is handed back on the manifest rather than dropped. The reconstructed
    # population has no batch labels -- the effects are already differenced -- so it cannot
    # recompute reliability, and conservative DE calling needs it. Storing a field and never
    # reading it is how a guard quietly stops guarding.
    manifest.notes["reliability"] = {
        f"{line}|{gene}": float(value)
        for line, gene, value in zip(lines, genes_perturbed, stored_reliability, strict=True)
        if np.isfinite(value)
    }
    return (
        PopulationData(control=control, perturbed=perturbed, feature_names=feature_names),
        manifest,
    )
