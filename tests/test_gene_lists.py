"""Tests for the shared gene-list reader.

The reader exists because `set(json.loads(text))` on a keyed gene-list file yields its dictionary
keys instead of its gene names, with no error and no shape disagreement. So the test that matters
is the one asserting the keyed object is unwrapped -- and, beside it, one pinning down what the
naive read would have produced, so the hazard stays documented in the suite rather than only in a
docstring.
"""

from __future__ import annotations

import json

import pytest

from geneflow.data.gene_lists import read_gene_list


def _write(tmp_path, name, payload):
    path = tmp_path / name
    path.write_text(json.dumps(payload))
    return path


def test_unwraps_the_keyed_object_the_held_out_sets_actually_use(tmp_path) -> None:
    """`kolf_novel_perturbations.json`'s real shape: names beside a count and a share."""
    path = _write(
        tmp_path,
        "novel.json",
        {"perturbations": ["AAA", "BBB", "CCC"], "usable": 3, "share_usable": 0.099},
    )
    assert read_gene_list(path) == ["AAA", "BBB", "CCC"]


def test_the_naive_read_would_have_returned_the_keys(tmp_path) -> None:
    """Pins the hazard itself, so nobody re-introduces the shortcut believing it is equivalent.

    This is the bug that did not happen: three plausible strings, no error, and a conversion
    restricted to genes named `perturbations`, `usable` and `share_usable`.
    """
    path = _write(
        tmp_path,
        "novel.json",
        {"perturbations": ["AAA", "BBB", "CCC"], "usable": 3, "share_usable": 0.099},
    )
    naive = set(json.loads(path.read_text()))
    assert naive == {"perturbations", "usable", "share_usable"}
    assert set(read_gene_list(path)).isdisjoint(naive)


def test_accepts_a_bare_list(tmp_path) -> None:
    assert read_gene_list(_write(tmp_path, "bare.json", ["X", "Y"])) == ["X", "Y"]


def test_passes_none_through(tmp_path) -> None:
    """Callers hand an optional argument straight in; None must not become an error."""
    assert read_gene_list(None) is None


def test_refuses_an_object_with_no_gene_list(tmp_path) -> None:
    path = _write(tmp_path, "nogenes.json", {"usable": 3, "share_usable": 0.1})
    with pytest.raises(ValueError, match="none of them is a gene list"):
        read_gene_list(path)


def test_refuses_an_object_carrying_several_gene_lists(tmp_path) -> None:
    """Resolving this by key order would silently pick one of two defensible answers."""
    path = _write(tmp_path, "both.json", {"genes": ["A"], "perturbations": ["B"]})
    with pytest.raises(ValueError, match="several gene lists"):
        read_gene_list(path)


def test_refuses_an_empty_list(tmp_path) -> None:
    """An empty target set would score nothing and report no error."""
    with pytest.raises(ValueError, match="no gene names"):
        read_gene_list(_write(tmp_path, "empty.json", {"perturbations": []}))


def test_refuses_a_scalar(tmp_path) -> None:
    """A string would otherwise iterate into one gene per character."""
    with pytest.raises(ValueError, match="not a list"):
        read_gene_list(_write(tmp_path, "scalar.json", {"genes": "AAA"}))
