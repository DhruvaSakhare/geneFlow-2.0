"""Symbol resolution between our data's HGNC vintage and an asset's.

The test that matters most is the refusal one. Recovering `CARS1` from `CARS` is worth having, but
handing `ALDH9A1` the vector STRING filed under `ALDH7` -- when `ALDH3B1` claims that name too --
would be a silent correctness bug that every downstream metric would absorb without complaint.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from geneflow.conditioning.symbols import SymbolResolver, remap_features

HEADER = "hgnc_id\tsymbol\tname\tprev_symbol\talias_symbol\n"


def _hgnc(tmp_path: Path, rows: list[tuple[str, str, str]]) -> Path:
    """A minimal hgnc_complete_set.txt: (symbol, prev_symbol, alias_symbol)."""
    path = tmp_path / "hgnc_complete_set.txt"
    lines = [HEADER]
    for i, (symbol, prev, alias) in enumerate(rows):
        lines.append(f"HGNC:{i}\t{symbol}\tname of {symbol}\t{prev}\t{alias}\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def test_resolves_a_renamed_gene(tmp_path: Path) -> None:
    path = _hgnc(tmp_path, [("CARS1", "CARS", ""), ("CEP43", "FGFR1OP", "FOP")])
    resolver = SymbolResolver.from_hgnc(path)
    assert resolver.resolve_one("CARS1", {"CARS", "TP53"}) == "CARS"
    assert resolver.resolve_one("CEP43", {"FGFR1OP"}) == "FGFR1OP"


def test_prefers_the_symbol_itself_over_any_earlier_name(tmp_path: Path) -> None:
    """A gene present under its own name must never be redirected."""
    path = _hgnc(tmp_path, [("CARS1", "CARS", "")])
    resolver = SymbolResolver.from_hgnc(path)
    assert resolver.resolve_one("CARS1", {"CARS1", "CARS"}) == "CARS1"


def test_prev_symbol_beats_alias_symbol(tmp_path: Path) -> None:
    """A rename is authoritative; an alias is a loose synonym."""
    path = _hgnc(tmp_path, [("NEW", "OLD_RENAME", "LOOSE_SYNONYM")])
    resolver = SymbolResolver.from_hgnc(path)
    assert resolver.resolve_one("NEW", {"OLD_RENAME", "LOOSE_SYNONYM"}) == "OLD_RENAME"


def test_refuses_a_name_two_current_genes_claim(tmp_path: Path) -> None:
    """The bug this module exists to not have: one gene taking another's vector."""
    path = _hgnc(tmp_path, [("ALDH9A1", "ALDH7", ""), ("ALDH3B1", "ALDH7", "")])
    resolver = SymbolResolver.from_hgnc(path)
    assert resolver.resolve_one("ALDH9A1", {"ALDH7"}) is None
    assert resolver.resolve_one("ALDH3B1", {"ALDH7"}) is None


def test_resolution_separates_ambiguous_from_absent(tmp_path: Path) -> None:
    """They need different responses: a better asset versus a decision."""
    path = _hgnc(
        tmp_path,
        [
            ("ALDH9A1", "ALDH7", ""),
            ("ALDH3B1", "ALDH7", ""),
            ("CARS1", "CARS", ""),
            ("GONE", "", ""),
        ],
    )
    resolver = SymbolResolver.from_hgnc(path)
    result = resolver.resolve(["CARS1", "ALDH9A1", "GONE", "TP53"], {"CARS", "ALDH7", "TP53"})

    assert result.direct == ["TP53"]
    assert result.resolved == {"CARS1": "CARS"}
    assert list(result.ambiguous) == ["ALDH9A1"]
    assert result.absent == ["GONE"]
    assert result.coverage == pytest.approx(0.5)


def test_summary_reports_every_category(tmp_path: Path) -> None:
    path = _hgnc(tmp_path, [("CARS1", "CARS", "")])
    resolver = SymbolResolver.from_hgnc(path)
    text = resolver.resolve(["CARS1", "TP53", "GONE"], {"CARS", "TP53"}).summary()
    assert "2/3 covered" in text
    assert "1 directly" in text
    assert "1 via earlier symbols" in text


def test_remap_features_makes_the_asked_symbol_work(tmp_path: Path) -> None:
    path = _hgnc(tmp_path, [("CARS1", "CARS", "")])
    resolver = SymbolResolver.from_hgnc(path)
    features = {"CARS": np.arange(4, dtype=np.float64), "TP53": np.ones(4)}

    remapped, resolution = remap_features(features, ["CARS1", "TP53"], resolver)

    np.testing.assert_array_equal(remapped["CARS1"], features["CARS"])
    # The original key survives: another context may still ask for it.
    assert "CARS" in remapped
    assert resolution.resolved == {"CARS1": "CARS"}


def test_from_hgnc_rejects_a_file_that_is_not_hgnc(tmp_path: Path) -> None:
    path = tmp_path / "hgnc_complete_set.txt"
    path.write_text("a\tb\n1\t2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not look like"):
        SymbolResolver.from_hgnc(path)


def test_from_hgnc_says_what_is_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="cannot be mapped between releases"):
        SymbolResolver.from_hgnc(tmp_path / "nope.txt")
