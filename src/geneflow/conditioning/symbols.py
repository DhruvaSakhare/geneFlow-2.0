"""Resolving gene symbols between our data and an external asset's vintage.

The problem this exists for, measured on 2026-12-27: of the 303 held-out KOLF2.1J genes, 48 had no
row in `string64.npz`. Almost none of that was missing biology. Our counts carry current HGNC
symbols and the embedding was built from an older release, so `CARS1` was stored as `CARS`,
`CEP43` as `FGFR1OP`, `ATP5MJ` as `ATP5MPL`. The vectors were there the whole time under names we
were not asking for.

That is not a cosmetic bug. A gene whose knowledge vector cannot be found is a gene the model has
no knowledge about: the conditioning token is masked and the model sees nothing. So a sixth of the
held-out set silently tested the fallback rather than the gene knowledge, for geneFlow and for the
STRING baseline that beats it alike.

**STRING's own `protein.aliases` table does not fix this**, which is worth stating because it is
the obvious thing to reach for and it was the first thing tried: that file is the same vintage as
the embedding, so it knows the old names but not the current ones. It recovered 8 of the 48. The
HGNC complete set, which records each current symbol's `prev_symbol` and `alias_symbol`, recovered
34, taking coverage from 255 to 289 of 303.

Two coverage numbers were quoted during this work and only one is right. Counting the symbols
that appear as *keys* in the embedding file gives 288 of 303; counting those that have an actual
vector gives **277**, and 277 is the number that matters. The file carries 18,533 keys but marks
287 of them absent through its `have` mask, so a name can be present with nothing behind it --
`CARS` and `SARS` are both keys with no embedding, which is why `CARS1` still cannot be placed
after resolution. Always count against what the loader returns, never against the key list.

The remaining 14 appear to be genuinely outside the asset, and they are reported rather than
patched: `CCDC103`, `MRPL12`, `POLR2J` and the like are absent under every name HGNC knows.

Ambiguity is the reason this is a module rather than a dictionary comprehension. 86 previous
symbols and 1,100 aliases are each claimed by more than one current gene -- `ASP` alone is an
alias of seven, `ALDH7` of two. Silently taking the first match would hand one gene another
gene's biology, which is strictly worse than having no vector at all: a masked token is honest,
and a confidently wrong vector is not. So a name claimed by more than one current symbol is
refused, and `prev_symbol` (an authoritative rename) is tried before `alias_symbol` (a loose
synonym).
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from geneflow.utils.logging import get_logger

logger = get_logger(__name__)

#: HGNC columns holding earlier names, in the order they are trusted.
NAME_COLUMNS = ("prev_symbol", "alias_symbol")


@dataclass
class SymbolResolution:
    """What a resolution attempt found, so coverage can be reported rather than assumed.

    Attributes:
        resolved: ``{asked_symbol: symbol_found_in_the_asset}``, for symbols that needed mapping.
            A symbol already present in the asset is not listed: it needed nothing.
        direct: Symbols that were already present under their own name.
        ambiguous: ``{asked_symbol: [candidate, ...]}`` refused because the older name is claimed
            by more than one current gene.
        absent: Symbols with no row under any name HGNC knows.
    """

    resolved: dict[str, str] = field(default_factory=dict)
    direct: list[str] = field(default_factory=list)
    ambiguous: dict[str, list[str]] = field(default_factory=dict)
    absent: list[str] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        """Fraction of the symbols asked for that ended up with a row."""
        total = len(self.direct) + len(self.resolved) + len(self.ambiguous) + len(self.absent)
        return (len(self.direct) + len(self.resolved)) / total if total else 0.0

    def summary(self) -> str:
        """One line for the log and the results table."""
        total = len(self.direct) + len(self.resolved) + len(self.ambiguous) + len(self.absent)
        return (
            f"{len(self.direct) + len(self.resolved)}/{total} covered "
            f"({len(self.direct)} directly, {len(self.resolved)} via earlier symbols), "
            f"{len(self.ambiguous)} ambiguous, {len(self.absent)} absent"
        )


class SymbolResolver:
    """Maps a current gene symbol to the name an older asset filed it under.

    Build with :meth:`from_hgnc`. The mapping is deliberately one-directional: we hold current
    symbols and need the asset's older ones, so an earlier name claimed by several current genes
    is unusable in this direction and is refused.
    """

    def __init__(self, earlier_names: Mapping[str, list[str]], claimed_by: Mapping[str, set[str]]):
        self._earlier = {k: list(v) for k, v in earlier_names.items()}
        self._claimed_by = {k: set(v) for k, v in claimed_by.items()}

    @classmethod
    def from_hgnc(cls, path: str | Path) -> SymbolResolver:
        """Read HGNC's complete set (the TSV, not the JSON).

        Args:
            path: ``hgnc_complete_set.txt``, from
                ``storage.googleapis.com/public-download-files/hgnc/tsv/tsv/``.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} does not exist. Without HGNC's table, symbols cannot be mapped between "
                "releases and a sixth of the held-out genes silently lose their knowledge vector."
            )
        # Some HGNC rows carry very long pipe-joined alias lists.
        csv.field_size_limit(10_000_000)
        earlier: dict[str, list[str]] = {}
        claimed: dict[str, set[str]] = {}
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if reader.fieldnames is None or "symbol" not in reader.fieldnames:
                raise ValueError(
                    f"{path} has no 'symbol' column; this does not look like hgnc_complete_set.txt"
                )
            for row in reader:
                current = (row.get("symbol") or "").strip()
                if not current:
                    continue
                names: list[str] = []
                for column in NAME_COLUMNS:
                    raw = (row.get(column) or "").strip().strip('"')
                    names.extend(name for name in raw.split("|") if name)
                if names:
                    earlier[current] = names
                for name in names:
                    claimed.setdefault(name, set()).add(current)
        logger.info(
            "%s: earlier names for %d current symbols; %d earlier names are claimed by more than "
            "one current symbol and will be refused",
            path.name,
            len(earlier),
            sum(1 for owners in claimed.values() if len(owners) > 1),
        )
        return cls(earlier, claimed)

    def resolve_one(self, symbol: str, available: Iterable[str] | set[str]) -> str | None:
        """The name ``symbol`` is filed under in ``available``, or ``None``.

        Returns ``symbol`` itself when it is already present. Otherwise tries each earlier name in
        `prev_symbol`-before-`alias_symbol` order, skipping any that another current gene also
        claims.
        """
        have = available if isinstance(available, set) else set(available)
        if symbol in have:
            return symbol
        for name in self._earlier.get(symbol, ()):
            if name not in have:
                continue
            owners = self._claimed_by.get(name, set())
            if len(owners) > 1:
                continue
            return name
        return None

    def resolve(self, symbols: Iterable[str], available: Iterable[str]) -> SymbolResolution:
        """Resolve many symbols, recording why each one failed.

        The distinction between ambiguous and absent is kept because they call for different
        responses: an absent gene needs a better asset, an ambiguous one needs a decision.
        """
        have = set(available)
        out = SymbolResolution()
        for symbol in symbols:
            if symbol in have:
                out.direct.append(symbol)
                continue
            found = self.resolve_one(symbol, have)
            if found is not None:
                out.resolved[symbol] = found
                continue
            clash = [
                name
                for name in self._earlier.get(symbol, ())
                if name in have and len(self._claimed_by.get(name, set())) > 1
            ]
            if clash:
                out.ambiguous[symbol] = clash
            else:
                out.absent.append(symbol)
        return out


def remap_features(
    features: Mapping[str, object],
    symbols: Iterable[str],
    resolver: SymbolResolver,
) -> tuple[dict[str, object], SymbolResolution]:
    """Re-key ``features`` so the symbols we hold find the vectors the asset stored.

    Returns the re-keyed mapping and the resolution, so a caller can log coverage. Entries the
    asset holds under names nobody asked for are kept: other contexts may ask for them.
    """
    resolution = resolver.resolve(symbols, features.keys())
    remapped = dict(features)
    for asked, found in resolution.resolved.items():
        remapped[asked] = features[found]
    if resolution.resolved:
        logger.info("symbol resolution: %s", resolution.summary())
    if resolution.ambiguous:
        logger.warning(
            "refused %d ambiguous symbol mappings rather than guess, e.g. %s. A wrong vector is "
            "worse than none: a masked token is honest.",
            len(resolution.ambiguous),
            dict(list(resolution.ambiguous.items())[:3]),
        )
    return remapped, resolution
