"""Assembling the conditioning.

Two shapes come out of the same sources, matching the two velocity fields:

* :meth:`ConditioningAssembler.assemble` — one flat vector, blocks concatenated in a fixed order
  with a coverage flag each, and the layout recorded so a block can be zeroed by name. This is
  what the FiLM baseline consumes.
* :meth:`ConditioningAssembler.assemble_blocks` — the blocks kept apart, ``{name: (batch, dim)}``
  plus per-layer coverage, which the cross-attention field tokenizes. This is the main path:
  ablating a layer there is masking a token, so the ablated model is the same model with less
  information rather than a differently shaped one.

Either way the question is the poster's: what does each knowledge layer buy?
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from geneflow.conditioning.base import ConditioningSource
from geneflow.utils.logging import get_logger

logger = get_logger(__name__)

#: Floor on a block's standard deviation, so a constant column does not divide by ~0. A column
#: that is constant over the training keys carries no information anyway.
_STD_FLOOR = 1e-6


@dataclass
class ConditioningVector:
    """A batch of conditioning vectors and their layout.

    Attributes:
        values: Shape ``(batch, dim)``, dtype float32.
        layout: ``{source_name: (start, stop)}`` column ranges into ``values``.
    """

    values: torch.Tensor
    layout: dict[str, tuple[int, int]]

    @property
    def dim(self) -> int:
        return int(self.values.shape[-1])

    def block(self, name: str) -> torch.Tensor:
        """The columns belonging to one source."""
        start, stop = self.layout[name]
        return self.values[..., start:stop]

    def zero_block(self, name: str) -> ConditioningVector:
        """A copy with one source's block zeroed, for ablations."""
        start, stop = self.layout[name]
        values = self.values.clone()
        values[..., start:stop] = 0.0
        return ConditioningVector(values=values, layout=dict(self.layout))


class ConditioningAssembler:
    """Turns ``(cell_line, target_gene)`` pairs into conditioning vectors.

    Args:
        sources: The conditioning sources to concatenate, in order.
        append_coverage: Append a 0/1 flag per source saying whether it had an entry. Without it
            the model cannot distinguish a missing annotation from a zero embedding.
        standardise: Standardise each block to zero mean and unit variance over the training
            keys, so that a 960-wide ESM-C block does not drown a 64-wide DepMap block.
    """

    def __init__(
        self,
        sources: list[ConditioningSource],
        append_coverage: bool = True,
        standardise: bool = True,
    ) -> None:
        self.sources = list(sources)
        self.append_coverage = append_coverage
        self.standardise = standardise
        self._stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        # Per-source embedding cache, ``{source: {key: (vector, covered)}}``. The keys of a run
        # are a few hundred genes and a handful of lines, each re-drawn in most batches, and the
        # sources behind them read files or run models, so this is computed once per run.
        self._cache: dict[str, dict[str, tuple[np.ndarray, bool]]] = {}
        self._fitted = False
        #: Layers whose external asset was absent at :meth:`fit` time. They keep their configured
        #: width and are reported as covering nothing, so they arrive as a masked token.
        self.unavailable: dict[str, str] = {}

    @property
    def dim(self) -> int:
        """Total width of the assembled vector."""
        width = sum(source.dim for source in self.sources)
        if self.append_coverage:
            width += len(self.sources)
        return width

    @property
    def layout(self) -> dict[str, tuple[int, int]]:
        """Column ranges per source, in assembly order."""
        layout: dict[str, tuple[int, int]] = {}
        start = 0
        for source in self.sources:
            layout[source.name] = (start, start + source.dim)
            start += source.dim
        if self.append_coverage:
            layout["_coverage"] = (start, start + len(self.sources))
        return layout

    @property
    def fitted(self) -> bool:
        """Whether :meth:`fit` has run. Nothing may be assembled before it has."""
        return self._fitted

    @property
    def layer_names(self) -> list[str]:
        """Layer names in token order, which is the order the sources were given in."""
        return [source.name for source in self.sources]

    def fit(
        self,
        cell_lines: Sequence[str],
        target_genes: Sequence[str],
        control_latents: Mapping[str, np.ndarray] | None = None,
        require_assets: bool = True,
    ) -> ConditioningAssembler:
        """Prepare every source on the training keys, then standardise over them.

        Two things happen here, and both must happen before a field is built:

        1. **Sources that learn something are fitted, from training keys only.**
           :class:`~geneflow.conditioning.cell_context.CellEmbeddingContext` summarises each
           line's control-cell latents, and its width is 0 until it has — which is why
           ``build_velocity_field`` refuses an unfitted assembler. Only the lines in
           ``cell_lines`` are summarised: a held-out line passed in ``control_latents`` is
           ignored, so the held-out context stays held out and arrives at evaluation time as a
           masked token rather than as a line the model has already seen.
        2. **Sources backed by an external asset are loaded**, once, here rather than per batch.

        Args:
            cell_lines: Training cell lines (duplicates are fine; the batch's own column works).
            target_genes: Training target genes, likewise.
            control_latents: ``{cell_line: (n_cells, latent_dim)}`` control-cell latents. Needed
                by any source that summarises a line's control population.
            require_assets: Raise when a source's external asset cannot be loaded. With
                ``False`` the layer is kept at its configured width and reported as covering
                nothing, i.e. a masked token on every row, and named in :attr:`unavailable`. The
                default is to raise, because an arm called "with STRING" that quietly ran on
                zeros would be read as evidence about STRING.

        Returns:
            ``self``, so ``assembler.fit(...)`` can be chained.
        """
        train_lines = sorted(set(cell_lines))
        train_genes = sorted(set(target_genes))
        self._cache.clear()
        self.unavailable.clear()

        for source in self.sources:
            self._prepare(source, train_lines, control_latents, require_assets=require_assets)

        zero_width = sorted(source.name for source in self.sources if source.dim <= 0)
        if zero_width:
            raise ValueError(
                f"conditioning layer(s) {zero_width} still have width 0 after fit; a source that "
                "learns its width (CellEmbeddingContext) needs control_latents for the training "
                "lines, and a zero-width layer would tokenize to nothing at all"
            )

        self._stats.clear()
        if self.standardise:
            for source in self.sources:
                keys = train_lines if source.key_kind == "cell_line" else train_genes
                self._stats[source.name] = self._block_stats(source, keys)

        self._fitted = True
        return self

    def _prepare(
        self,
        source: ConditioningSource,
        train_lines: list[str],
        control_latents: Mapping[str, np.ndarray] | None,
        require_assets: bool,
    ) -> None:
        """Fit or load one source, from the training keys only."""
        needs_latents = source.key_kind == "cell_line" and hasattr(source, "fit")
        if needs_latents and source.dim <= 0:
            if not control_latents:
                raise ValueError(
                    f"conditioning layer {source.name!r} summarises a cell line's control "
                    "population and has width 0 until it has seen one: pass control_latents "
                    "({cell_line: (n_cells, latent_dim)}) to fit()"
                )
            # Training lines only. Anything else in control_latents is a held-out context.
            seen = {line: control_latents[line] for line in train_lines if line in control_latents}
            if not seen:
                raise ValueError(
                    f"conditioning layer {source.name!r} got control latents for "
                    f"{sorted(control_latents)} but the training lines are {train_lines}; no "
                    "training line has control cells to summarise"
                )
            source.fit(seen)
            return

        # ``is_loaded`` is what marks a source as asset-backed and idempotently loadable; a
        # source without it (e.g. TFActivityContext.load, a classmethod taking a path) is left
        # to whoever constructed it.
        loader = getattr(source, "load", None)
        if loader is None or not hasattr(source, "is_loaded") or source.is_loaded:
            return
        try:
            loader()
        except (FileNotFoundError, ValueError, NotImplementedError) as exc:
            if require_assets:
                raise
            self.unavailable[source.name] = str(exc)
            logger.warning(
                "%s: asset unavailable (%s); the layer stays at width %d and is masked on every "
                "row",
                source.name,
                exc,
                source.dim,
            )

    def _block_stats(
        self, source: ConditioningSource, keys: list[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Mean and std of one block over the covered training keys.

        Uncovered keys are excluded rather than counted as zeros: their rows are zeros only
        because the source has no entry, and letting them into the statistics would shrink the
        mean of every well-covered gene towards the gaps.
        """
        values, covered = self._embed(source, keys)
        rows = values[covered]
        if rows.shape[0] == 0:
            return (
                np.zeros(source.dim, dtype=np.float32),
                np.ones(source.dim, dtype=np.float32),
            )
        mean = rows.mean(axis=0).astype(np.float32)
        std = np.maximum(rows.std(axis=0), _STD_FLOOR).astype(np.float32)
        return mean, std

    def state_dict(self) -> dict[str, object]:
        """Everything :meth:`fit` decided, so a checkpoint can carry it.

        A trained checkpoint is not self-contained without this. The field's weights were trained
        against a particular token layout and a particular standardisation, and both are decided
        here rather than in the model: the per-block mean and std, which sources turned out to be
        unavailable, and any source that learns from data. Evaluating a checkpoint against a
        freshly fitted assembler would standardise its inputs differently from training, which
        changes every prediction and raises no error.
        """
        return {
            "fitted": self._fitted,
            "standardise": self.standardise,
            # In order: the layout is positional, so a config that builds the same sources in a
            # different order would read every block as the wrong layer.
            "source_names": [source.name for source in self.sources],
            "unavailable": dict(self.unavailable),
            "stats": {
                name: [mean.tolist(), std.tolist()] for name, (mean, std) in self._stats.items()
            },
            "sources": {
                source.name: source.state_dict()
                for source in self.sources
                if hasattr(source, "state_dict")
            },
        }

    def load_state_dict(self, state: Mapping[str, object]) -> ConditioningAssembler:
        """Restore :meth:`state_dict`, in place of calling :meth:`fit`.

        Raises:
            KeyError: If the saved state names a source this assembler does not have, or omits
                one that learns from data. Either way the token layout would differ from the one
                the weights were trained against, and a quiet mismatch is worse than a stop.
        """
        saved_sources = dict(state.get("sources", {}) or {})  # type: ignore[arg-type]
        by_name = {source.name: source for source in self.sources}

        saved_names = list(state.get("source_names", []) or [])  # type: ignore[arg-type]
        built_names = [source.name for source in self.sources]
        if saved_names and saved_names != built_names:
            raise KeyError(
                f"the saved conditioning state was fitted over sources {saved_names}, and this "
                f"config does not build the same ones in the same order: {built_names}. The "
                "token layout is positional, so the weights would read every block as the wrong "
                "layer."
            )
        unknown = sorted(set(saved_sources) - set(by_name))
        if unknown:
            raise KeyError(
                f"the saved conditioning state names source(s) {unknown}, which this config does "
                f"not build; it has {sorted(by_name)}. The token layout would not match the "
                "weights."
            )
        missing = sorted(
            name
            for name, source in by_name.items()
            if hasattr(source, "load_state_dict") and name not in saved_sources
        )
        if missing:
            raise KeyError(
                f"source(s) {missing} learn from data but the saved state carries nothing for "
                "them; this checkpoint predates conditioning persistence, so it can only be "
                "evaluated by refitting on the exact training contexts it was trained on"
            )
        for name, source_state in saved_sources.items():
            by_name[name].load_state_dict(source_state)

        # Asset-backed sources keep nothing in the checkpoint — their vectors are a frozen file on
        # disk — but they still have to be *read*, or their blocks restore as zeros and their
        # coverage flags as "not covered", which is a different input from the one that was
        # trained on and raises nothing.
        for source in self.sources:
            if source.name in saved_sources:
                continue
            loader = getattr(source, "load", None)
            if loader is None or not hasattr(source, "is_loaded") or source.is_loaded:
                continue
            try:
                loader()
            except (FileNotFoundError, ValueError, NotImplementedError) as exc:
                # Recorded, not raised: a layer listed as unavailable when the checkpoint was
                # written was masked during training too, so masking it now is faithful.
                self.unavailable[source.name] = str(exc)
                logger.warning(
                    "%s: asset unavailable on restore (%s); the layer is masked on every row, "
                    "as it was when this checkpoint was written",
                    source.name,
                    exc,
                )

        self.standardise = bool(state.get("standardise", self.standardise))
        self.unavailable = dict(state.get("unavailable", {}) or {})  # type: ignore[arg-type]
        self._stats = {
            str(name): (
                np.asarray(pair[0], dtype=np.float32),
                np.asarray(pair[1], dtype=np.float32),
            )
            for name, pair in dict(state.get("stats", {}) or {}).items()  # type: ignore[arg-type]
        }
        self._fitted = bool(state.get("fitted", True))
        return self

    def assemble(
        self,
        cell_lines: list[str],
        target_genes: list[str],
        device: torch.device | str = "cpu",
    ) -> ConditioningVector:
        """Build conditioning vectors for a batch.

        Args:
            cell_lines: One cell line per row.
            target_genes: One target gene per row, same length.
            device: Where to place the resulting tensor.
        """
        if len(cell_lines) != len(target_genes):
            raise ValueError("cell_lines and target_genes must have the same length")
        self._require_fitted()

        columns: list[np.ndarray] = []
        flags: list[np.ndarray] = []
        for source in self.sources:
            values, covered = self._block(source, cell_lines, target_genes)
            columns.append(values)
            flags.append(covered.astype(np.float32))
        if self.append_coverage:
            columns.append(np.stack(flags, axis=1))

        values = np.concatenate(columns, axis=1) if columns else np.zeros((len(cell_lines), 0))
        return ConditioningVector(
            values=torch.as_tensor(values, dtype=torch.float32, device=device),
            layout=self.layout,
        )

    def assemble_blocks(
        self,
        cell_lines: list[str],
        target_genes: list[str],
        device: torch.device | str = "cpu",
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Build the per-layer blocks for the cross-attention field.

        Args:
            cell_lines: One cell line per row.
            target_genes: One target gene per row, same length.
            device: Where to place the resulting tensors.

        Returns:
            ``(blocks, coverage)`` where ``blocks`` is ``{name: (batch, source.dim)}`` and
            ``coverage`` is ``{name: (batch,)}`` boolean. A row a source has no entry for is
            zero-filled in ``blocks`` and False in ``coverage``; the tokenizer turns that into a
            masked token, so the model never has to guess whether a zero means "no annotation" or
            "an embedding that happens to be zero".
        """
        if len(cell_lines) != len(target_genes):
            raise ValueError("cell_lines and target_genes must have the same length")
        self._require_fitted()

        blocks: dict[str, torch.Tensor] = {}
        coverage: dict[str, torch.Tensor] = {}
        for source in self.sources:
            values, covered = self._block(source, cell_lines, target_genes)
            blocks[source.name] = torch.as_tensor(values, dtype=torch.float32, device=device)
            coverage[source.name] = torch.as_tensor(covered, dtype=torch.bool, device=device)
        return blocks, coverage

    def layer_dims(self) -> dict[str, int]:
        """``{source_name: width}``, the argument LayerTokenizer expects."""
        return {source.name: source.dim for source in self.sources}

    # ------------------------------------------------------------------ internals

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(
                "ConditioningAssembler.fit has not been called: fit it on the training cell "
                "lines and target genes (with the training lines' control latents) before "
                "assembling. Assembling first would silently produce zero-width blocks for any "
                "layer that learns its width."
            )

    def _keys_for(
        self, source: ConditioningSource, cell_lines: Sequence[str], target_genes: Sequence[str]
    ) -> list[str]:
        if source.key_kind == "cell_line":
            return list(cell_lines)
        if source.key_kind == "target_gene":
            return list(target_genes)
        raise ValueError(
            f"conditioning layer {source.name!r} has key_kind {source.key_kind!r}; expected "
            "'cell_line' or 'target_gene'"
        )

    def _block(
        self, source: ConditioningSource, cell_lines: Sequence[str], target_genes: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """One layer's ``(values, covered)`` for a batch, standardised.

        Uncovered rows are re-zeroed after standardisation: standardising a zero row would shift
        it to ``-mean/std``, which is a value the model cannot tell from a real embedding. A
        missing entry stays a zero row plus a False flag, and the tokenizer masks it.
        """
        keys = self._keys_for(source, cell_lines, target_genes)
        values, covered = self._embed(source, keys)
        if source.name in self.unavailable:
            covered = np.zeros(len(keys), dtype=bool)
        if self.standardise and source.name in self._stats:
            mean, std = self._stats[source.name]
            values = (values - mean) / std
        values = values.astype(np.float32, copy=False)
        values[~covered] = 0.0
        return values, covered

    def _embed(
        self, source: ConditioningSource, keys: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Embed ``keys`` through the per-run cache.

        A source is asked only for keys it has not been asked for yet in this run, which matters
        because the keys repeat across every batch while the sources behind them read files.
        """
        cache = self._cache.setdefault(source.name, {})
        fresh = sorted({key for key in keys if key not in cache})
        if fresh:
            embedded = np.asarray(source.embed(fresh), dtype=np.float32)
            if embedded.shape != (len(fresh), source.dim):
                raise ValueError(
                    f"conditioning layer {source.name!r} returned {embedded.shape} for "
                    f"{len(fresh)} keys, expected {(len(fresh), source.dim)}"
                )
            covered = np.asarray(source.covers(fresh), dtype=bool)
            if covered.shape != (len(fresh),):
                raise ValueError(
                    f"conditioning layer {source.name!r} reported coverage {covered.shape} for "
                    f"{len(fresh)} keys"
                )
            for row, key in enumerate(fresh):
                cache[key] = (embedded[row], bool(covered[row]))

        if not keys:
            return (
                np.zeros((0, source.dim), dtype=np.float32),
                np.zeros(0, dtype=bool),
            )
        values = np.stack([cache[key][0] for key in keys]).astype(np.float32)
        flags = np.array([cache[key][1] for key in keys], dtype=bool)
        return values, flags
