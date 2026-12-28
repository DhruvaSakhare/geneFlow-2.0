"""What a dataset *is*, as far as the rest of geneFlow is concerned.

The project has two datasets and they are not shaped alike. KOLF2.1J is one iPSC line at 2.5M
cells, z-scored against same-batch NTCs, split by holding out perturbations. The public CRISPRi
collection is seven lines of log1p counts, split by holding one line out. Before this module
they were two code paths; here they are one interface with per-dataset answers to four
questions:

1. **Where the cells are** — one ``.h5ad`` per context, under a root.
2. **What the ``obs`` columns are called** — nobody agrees on this.
3. **How it is normalised** — including whether the atlas's own batch handling applies.
4. **How it is split** — a held-out context or a held-out perturbation. Different claims; see
   :mod:`geneflow.data.splits`.

Contexts are namespaced by dataset (``kolf21j:KOLF2.1J``). Two datasets can both ship a line
called K562 while having gone through different protocols; collapsing them would silently merge
two populations and then "leave K562 out" would leave only half of it out.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

#: Split strategy per dataset kind. Not a default to be overridden casually: a single-context
#: dataset *cannot* hold out a context, and a many-context dataset holding out perturbations
#: answers a different question from the challenge's.
SPLIT_STRATEGIES = ("leave_one_line_out", "held_out_perturbation")

#: On-disk formats a dataset can be in. ``h5ad`` is read by :mod:`geneflow.data.loaders`;
#: ``xatlas_parquet`` is the X-Atlas token layout read by :mod:`geneflow.data.xatlas`. The
#: format is config, not a guess from the file extension, so a mis-declared dataset fails with
#: "this dataset says h5ad" rather than with an opaque parse error two layers down.
DATASET_FORMATS = ("h5ad", "xatlas_parquet")

#: What ``var`` is indexed by, and therefore what has to be translated before two datasets can
#: share a feature axis. ``token_id`` is X-Atlas's integer gene tokens, which mean nothing
#: without ``gene_metadata``.
VAR_INDEX_KINDS = ("symbol", "ensembl", "token_id")

#: The naming a :class:`~geneflow.models.predictor.PopulationData`'s ``feature_names`` is in.
FEATURE_SPACES = ("symbol", "ensembl")


@dataclass(frozen=True)
class ObsKeys:
    """Which ``obs`` columns carry what."""

    target_gene: str = "target_gene"
    cell_line: str | None = "cell_line"
    batch: str | None = None
    control_flag: str | None = None


@dataclass(frozen=True)
class VarKeys:
    """How one dataset names its genes, and where the other naming lives.

    Every file in the collection measures genes, and no two of them agree on how to say so:
    Replogle's lines index ``var`` by symbol with ``ensembl_id`` alongside, the GSE264667 lines
    index by Ensembl ID with ``gene_name`` alongside, and X-Atlas ships integer tokens that mean
    nothing without its metadata table. Recording that per dataset is what lets
    :func:`geneflow.data.harmonise.resolve_feature_names` put them all on one axis; guessing from
    the first few values works until a symbol list happens to start with ``ENSG``.

    Attributes:
        index: What ``var_names`` holds. One of :data:`VAR_INDEX_KINDS`.
        symbol_column: ``var`` column holding gene symbols, when the index does not.
        ensembl_column: ``var`` column holding Ensembl IDs, when the index does not.
        feature_space: Which naming this dataset is resolved *to*. Symbols are the default
            because that is what cell-eval2 and the conditioning tables speak, at the cost of
            the handful of genes whose symbol has been renamed since the file was written.
        gene_metadata: Token -> gene table, for ``token_id`` indices. Relative to the dataset
            root like every other path.
    """

    index: str = "symbol"
    symbol_column: str | None = None
    ensembl_column: str | None = None
    feature_space: str = "symbol"
    gene_metadata: Path | None = None

    def __post_init__(self) -> None:
        if self.index not in VAR_INDEX_KINDS:
            raise ValueError(f"unknown var index kind {self.index!r}; expected {VAR_INDEX_KINDS}")
        if self.feature_space not in FEATURE_SPACES:
            raise ValueError(
                f"unknown feature space {self.feature_space!r}; expected {FEATURE_SPACES}"
            )
        if self.index == "token_id" and self.gene_metadata is None:
            raise ValueError(
                "var index 'token_id' needs var_keys.gene_metadata: integer gene tokens cannot "
                "be resolved to a gene name without the metadata table"
            )

    @property
    def resolved_column(self) -> str | None:
        """The ``var`` column to read, or ``None`` when the index itself is already right."""
        if self.index == self.feature_space:
            return None
        return self.symbol_column if self.feature_space == "symbol" else self.ensembl_column


@dataclass(frozen=True)
class ReadSpec:
    """How much of a dataset to pull off disk at once.

    None of these change what the data *means*, which is why they are separate from
    :class:`NormalisationSpec`: they are the difference between a loader that works on a laptop
    and one that is killed by the out-of-memory reaper on a 189 GB column-compressed file.

    Attributes:
        chunk_size: Cells per read. Expression is assembled chunk by chunk, so peak memory is
            this times the gene count, not the file's cell count.
        max_cells_per_group: Cap on cells kept per ``(cell line, target gene)`` population.
            ``None`` keeps everything, which for KOLF2.1J means 2.66M cells. A few hundred cells
            is already far above cell-eval2's 50-cell floor, and the cap is what makes a
            population assemblable without reading every cell.
        max_control_cells: Separate cap for the control population, which every experiment in
            the context is compared against and so deserves more cells than any one of them.
            ``None`` falls back to ``max_cells_per_group``.
        min_cells_per_group: Populations thinner than this are dropped rather than scored. A
            twelve-cell "population" is a point estimate with a population's confidence.
    """

    chunk_size: int = 50_000
    max_cells_per_group: int | None = None
    max_control_cells: int | None = None
    min_cells_per_group: int = 1

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be at least 1, got {self.chunk_size}")
        for name in ("max_cells_per_group", "max_control_cells"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be at least 1 or None, got {value}")
        if self.min_cells_per_group < 1:
            raise ValueError(
                f"min_cells_per_group must be at least 1, got {self.min_cells_per_group}"
            )

    @property
    def control_cap(self) -> int | None:
        """Cells to keep for the control population."""
        return self.max_control_cells if self.max_control_cells is not None else (
            self.max_cells_per_group
        )


@dataclass(frozen=True)
class NormalisationSpec:
    """Per-dataset expression normalisation.

    Attributes:
        target_sum: Library size each cell is normalised to, or ``None`` for none at all --
            needed by the cell-eval2 counts path, where any scaling makes integer counts
            fractional and the scorer refuses them.
        log1p: Whether ``log(1 + x)`` follows.
        zscore_against_ntc: Whether each cell is z-scored against the non-targeting controls of
            its own batch. KOLF2.1J does this; the seven-line collection does not.
        min_controls_per_batch: Floor on NTC cells per batch, below which the statistics are
            noise.
    """

    target_sum: float = 1e4
    log1p: bool = True
    zscore_against_ntc: bool = False
    min_controls_per_batch: int = 10

    @property
    def units(self) -> str:
        """What a value *means* after this pipeline: ``"zscore"`` or ``"log1p"`` or ``"cpm"``.

        This is the thing that makes two datasets joinable or not. A z-scored cell says "so many
        standard deviations from an unperturbed cell processed alongside me"; a log1p cell says
        "this much expression". They are not the same quantity, and a model trained on both at
        once without being told which is which is fitting two distributions as if they were one.
        """
        if self.zscore_against_ntc:
            return "zscore"
        return "log1p" if self.log1p else "cpm"


@dataclass(frozen=True)
class SplitPolicy:
    """How one dataset is split.

    Attributes:
        strategy: One of :data:`SPLIT_STRATEGIES`.
        val_fraction: Share of perturbations held out for model selection
            (``held_out_perturbation`` only).
        test_fraction: Share held out for the final numbers (same).
        n_val_lines: Training lines set aside for validation (``leave_one_line_out`` only).
        n_folds: Cross-validation folds, where the strategy supports them.
        seed: Fixed across ablation runs so the comparison is like for like.
    """

    strategy: str = "leave_one_line_out"
    val_fraction: float = 0.1
    test_fraction: float = 0.1
    n_val_lines: int = 1
    n_folds: int = 5
    seed: int = 0

    def __post_init__(self) -> None:
        if self.strategy not in SPLIT_STRATEGIES:
            raise ValueError(
                f"unknown split strategy {self.strategy!r}; expected one of {SPLIT_STRATEGIES}"
            )


@dataclass(frozen=True)
class DatasetSpec:
    """One dataset, as configured.

    Attributes:
        name: Short identifier, used to namespace contexts and name latent caches.
        root: Directory the paths are relative to.
        paths: Context name -> file, or several files, relative to ``root``. A single-context
            dataset has exactly one entry. Several files per context is not a convenience: the
            VCC 2025 H1 line genuinely ships as three files that share their control cells, so
            the context, not the file, has to be the unit — see
            :func:`geneflow.data.loaders.load_population` for the deduplication that implies.
        format: On-disk format, one of :data:`DATASET_FORMATS`.
        obs_keys: Column names in ``obs``.
        var_keys: Gene naming, see :class:`VarKeys`.
        read: Chunking and per-group caps, see :class:`ReadSpec`.
        control_label: The value in the target-gene column marking a non-targeting cell. Differs
            per source (``control``, ``non-targeting``, ``NTC``, ``Non-Targeting``) and is the
            single most consequential thing to get wrong: a mismatch produces an empty control
            population and an "effect" measured against nothing.
        normalisation: See :class:`NormalisationSpec`.
        split: See :class:`SplitPolicy`.
        latent_cache: Where encoded cells for this dataset live. Separate per dataset *and* per
            latent space, or a PCA run quietly reads VAE latents.
        weight: Relative sampling weight in joint training. ``None`` means "derive it", see
            :func:`geneflow.data.multi.sampling_weights`.
    """

    name: str
    root: Path
    paths: Mapping[str, Path | tuple[Path, ...]]
    format: str = "h5ad"
    obs_keys: ObsKeys = field(default_factory=ObsKeys)
    var_keys: VarKeys = field(default_factory=VarKeys)
    read: ReadSpec = field(default_factory=ReadSpec)
    control_label: str = "non-targeting"
    normalisation: NormalisationSpec = field(default_factory=NormalisationSpec)
    split: SplitPolicy = field(default_factory=SplitPolicy)
    latent_cache: Path | None = None
    weight: float | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a dataset needs a name; it namespaces contexts and caches")
        if not self.paths:
            raise ValueError(f"dataset {self.name!r} lists no files")
        if self.format not in DATASET_FORMATS:
            raise ValueError(
                f"dataset {self.name!r} has unknown format {self.format!r}; "
                f"expected one of {DATASET_FORMATS}"
            )
        if self.is_single_context and self.split.strategy == "leave_one_line_out":
            raise ValueError(
                f"dataset {self.name!r} has one context ({self.contexts[0]}) but is configured "
                "for leave_one_line_out, which would leave nothing to train on; use "
                "held_out_perturbation"
            )
        if self.normalisation.zscore_against_ntc and not self.obs_keys.batch:
            raise ValueError(
                f"dataset {self.name!r} z-scores against same-batch controls but no batch column "
                "is configured; set obs_keys.batch"
            )

    @property
    def contexts(self) -> list[str]:
        """Cell lines this dataset covers, in config order."""
        return list(self.paths)

    @property
    def is_single_context(self) -> bool:
        return len(self.paths) == 1

    @property
    def qualified_contexts(self) -> list[str]:
        """Contexts namespaced by dataset, e.g. ``kolf21j:KOLF2.1J``."""
        return [qualify(self.name, context) for context in self.contexts]

    def paths_for(self, context: str) -> list[Path]:
        """Every file making up one context, in config order.

        One entry for most contexts; three for VCC 2025's H1, which is why this exists at all.
        """
        key = context.split(":", 1)[1] if ":" in context else context
        if key not in self.paths:
            raise KeyError(f"dataset {self.name!r} has no context {key!r}; has {self.contexts}")
        entry = self.paths[key]
        files = entry if isinstance(entry, (tuple, list)) else (entry,)
        return [Path(self.root) / Path(str(one)) for one in files]

    def path_for(self, context: str) -> Path:
        """The single file making up one context.

        Raises:
            ValueError: If the context spans several files, where picking one silently would
                drop most of its cells. Use :meth:`paths_for`.
        """
        files = self.paths_for(context)
        if len(files) != 1:
            raise ValueError(
                f"context {context!r} of dataset {self.name!r} spans {len(files)} files; "
                "use paths_for() so none of them is silently dropped"
            )
        return files[0]

    @property
    def gene_metadata_path(self) -> Path | None:
        """Absolute-ish path to the token -> gene table, for token-indexed datasets."""
        if self.var_keys.gene_metadata is None:
            return None
        return Path(self.root) / self.var_keys.gene_metadata


def qualify(dataset: str, context: str) -> str:
    """Namespace a context by its dataset."""
    return context if ":" in context else f"{dataset}:{context}"


def unqualify(qualified: str) -> tuple[str, str]:
    """Split ``dataset:context`` back apart."""
    if ":" not in qualified:
        raise ValueError(f"{qualified!r} is not a qualified context (expected 'dataset:context')")
    dataset, context = qualified.split(":", 1)
    return dataset, context


def _obs_keys(raw: Mapping[str, Any]) -> ObsKeys:
    return ObsKeys(
        target_gene=raw.get("target_gene", "target_gene"),
        cell_line=raw.get("cell_line"),
        batch=raw.get("batch"),
        control_flag=raw.get("control_flag"),
    )


def _var_keys(raw: Mapping[str, Any]) -> VarKeys:
    metadata = raw.get("gene_metadata")
    return VarKeys(
        index=str(raw.get("index", "symbol")),
        symbol_column=raw.get("symbol_column"),
        ensembl_column=raw.get("ensembl_column"),
        feature_space=str(raw.get("feature_space", "symbol")),
        gene_metadata=Path(str(metadata)) if metadata else None,
    )


def _read_spec(raw: Mapping[str, Any]) -> ReadSpec:
    def optional_int(key: str) -> int | None:
        value = raw.get(key)
        return None if value is None else int(value)

    return ReadSpec(
        chunk_size=int(raw.get("chunk_size", 50_000)),
        max_cells_per_group=optional_int("max_cells_per_group"),
        max_control_cells=optional_int("max_control_cells"),
        min_cells_per_group=int(raw.get("min_cells_per_group", 1)),
    )


def _normalisation(raw: Mapping[str, Any]) -> NormalisationSpec:
    return NormalisationSpec(
        target_sum=float(raw.get("target_sum", 1e4)),
        log1p=bool(raw.get("log1p", True)),
        zscore_against_ntc=bool(raw.get("zscore_against_ntc", False)),
        min_controls_per_batch=int(raw.get("min_controls_per_batch", 10)),
    )


def _split_policy(raw: Mapping[str, Any], single_context: bool) -> SplitPolicy:
    default = "held_out_perturbation" if single_context else "leave_one_line_out"
    return SplitPolicy(
        strategy=raw.get("strategy", default),
        val_fraction=float(raw.get("val_fraction", 0.1)),
        test_fraction=float(raw.get("test_fraction", 0.1)),
        n_val_lines=int(raw.get("n_val_lines", 1)),
        n_folds=int(raw.get("n_folds", 5)),
        seed=int(raw.get("seed", 0)),
    )


def _one_entry_paths(entry: Any) -> Path | tuple[Path, ...]:
    """One context's files: ``path: x.h5ad``, ``paths: [a, b]``, or a bare string."""
    if isinstance(entry, Mapping):
        many = entry.get("paths")
        if many:
            return tuple(Path(str(one)) for one in many)
        return Path(str(entry["path"]))
    if isinstance(entry, Sequence) and not isinstance(entry, str):
        return tuple(Path(str(one)) for one in entry)
    return Path(str(entry))


def _paths(raw: Mapping[str, Any]) -> dict[str, Path | tuple[Path, ...]]:
    """Read ``cell_lines: {K562: {path: ...}}``, or a single ``path``/``paths`` + ``cell_line``."""
    lines = raw.get("cell_lines")
    if lines:
        return {str(line): _one_entry_paths(entry) for line, entry in lines.items()}
    if raw.get("path") or raw.get("paths"):
        context = str(raw.get("cell_line") or raw.get("name") or "default")
        return {context: _one_entry_paths(raw)}
    return {}


def spec_from_config(raw: Mapping[str, Any], name: str | None = None) -> DatasetSpec:
    """Build one :class:`DatasetSpec` from a config's ``data`` block.

    Accepts both shapes already in ``configs/data/``: the seven-line file's ``cell_lines`` map
    and KOLF2.1J's single ``path`` plus ``cell_line``.
    """
    resolved = name or raw.get("name")
    if not resolved:
        raise ValueError("dataset config has no name; set data.name")
    paths = _paths(raw)
    latents = raw.get("latents") or {}
    spec_paths: dict[str, Path | tuple[Path, ...]] = dict(paths) or {
        str(raw.get("cell_line", resolved)): Path(f"{resolved}.h5ad")
    }
    return DatasetSpec(
        name=str(resolved),
        root=Path(str(raw.get("root", "data"))),
        paths=spec_paths,
        format=str(raw.get("format", "h5ad")),
        var_keys=_var_keys(raw.get("var_keys") or {}),
        read=_read_spec(raw.get("read") or {}),
        obs_keys=_obs_keys(raw.get("obs_keys") or {}),
        control_label=str(raw.get("control_label", "non-targeting")),
        normalisation=_normalisation(raw.get("preprocessing") or {}),
        split=_split_policy(raw.get("split") or {}, single_context=len(spec_paths) == 1),
        latent_cache=Path(str(latents["cache"])) if latents.get("cache") else None,
        weight=float(raw["weight"]) if raw.get("weight") is not None else None,
    )


def with_control_cap(specs: Sequence[DatasetSpec], cap: int | None) -> list[DatasetSpec]:
    """Override every spec's control-cell cap, so a caller's value beats the config's.

    The cap binds while reading, inside the loader: :attr:`ReadSpec.control_cap` decides how many
    control cells are ever materialised, so a command-line value applied to the returned matrix can
    only ever shrink what the loader already chose. On a config capped at 10,000 a request for
    20,000 is then silently a no-op -- it "works" for every value BELOW the config's, which is the
    worst way for a knob to fail. Overriding the spec before the load is what makes the request
    real, and it is done here rather than by editing a config's default because several runs read
    the same config and a changed default would move their numbers without anyone asking.

    Args:
        specs: The dataset specs to adjust.
        cap: Control cells to keep per context, or None to leave each spec as configured.

    Returns:
        New specs; the originals are frozen and untouched.
    """
    if cap is None:
        return list(specs)
    return [replace(spec, read=replace(spec.read, max_control_cells=cap)) for spec in specs]


def specs_from_config(cfg: Mapping[str, Any]) -> list[DatasetSpec]:
    """Read every dataset a run should load.

    Two shapes are accepted, so existing single-dataset configs keep working:

    * ``data:`` — one dataset, as ``configs/data/perturb_seq.yaml`` and ``kolf21j.yaml`` are
      written today.
    * ``datasets:`` — a mapping of name -> the same block, for joint training. Each entry may
      also carry ``split:`` and ``weight:`` of its own.

    The per-dataset ``split`` block is read from inside the dataset entry under ``datasets:``,
    and from the top-level ``split:`` for the single-dataset shape.
    """
    if cfg.get("datasets"):
        specs = []
        for name, raw in cfg["datasets"].items():
            entry = dict(raw.get("data", raw))
            if "split" in raw and "split" not in entry:
                entry["split"] = raw["split"]
            if "weight" in raw and "weight" not in entry:
                entry["weight"] = raw["weight"]
            specs.append(spec_from_config(entry, name=str(name)))
        return specs

    data = cfg.get("data")
    if not data:
        raise ValueError("config has neither a 'data' block nor a 'datasets' mapping")
    entry = dict(data)
    if "split" in cfg and "split" not in entry:
        entry["split"] = cfg["split"]
    return [spec_from_config(entry)]
