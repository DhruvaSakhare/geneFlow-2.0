"""Tests for the GO layer, against hand-written ontology and annotation files.

The propagation is the part worth testing. A gene annotated to a deep term is thereby annotated to
every ancestor of that term, and skipping that step is not a visible error -- it produces a layer
where two genes in the same process share no feature unless a curator happened to annotate them at
the same depth. The layer would then score as "GO carries little signal", which is a claim about
curation practice wearing the costume of a claim about biology.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from geneflow.conditioning.gene_knowledge import GOTerms

# A deliberately small DAG with the shapes that matter: a chain, a term with two parents, a
# part_of relation, and an obsolete term.
#
#   process (BP)
#     +-- signalling (BP)
#     |     +-- kinase signalling (BP)   <- also part_of "membrane signalling"
#     +-- membrane signalling (BP)
#   binding (MF)
#     +-- atp binding (MF)
#   dead term (BP, obsolete)
OBO = """format-version: 1.2

[Term]
id: GO:0000001
name: process
namespace: biological_process

[Term]
id: GO:0000002
name: signalling
namespace: biological_process
is_a: GO:0000001 ! process

[Term]
id: GO:0000003
name: membrane signalling
namespace: biological_process
is_a: GO:0000001 ! process

[Term]
id: GO:0000004
name: kinase signalling
namespace: biological_process
is_a: GO:0000002 ! signalling
relationship: part_of GO:0000003 ! membrane signalling

[Term]
id: GO:0000005
name: binding
namespace: molecular_function

[Term]
id: GO:0000006
name: atp binding
namespace: molecular_function
is_a: GO:0000005 ! binding

[Term]
id: GO:0000007
name: dead term
namespace: biological_process
is_a: GO:0000001 ! process
is_obsolete: true

[Typedef]
id: part_of
name: part of
"""


def _gaf(rows: list[tuple[str, str, str, str]]) -> str:
    """Build a GAF body from (symbol, term, qualifier, aspect) tuples."""
    lines = ["!gaf-version: 2.2"]
    for symbol, term, qualifier, aspect in rows:
        fields = [""] * 17
        fields[2] = symbol
        fields[3] = qualifier
        fields[4] = term
        fields[6] = "IDA"
        fields[8] = aspect
        lines.append("\t".join(fields))
    return "\n".join(lines) + "\n"


@pytest.fixture
def ontology(tmp_path: Path) -> Path:
    path = tmp_path / "go-basic.obo"
    path.write_text(OBO)
    return path


def test_annotations_propagate_to_every_ancestor(ontology: Path, tmp_path: Path) -> None:
    """A gene annotated to a leaf carries every ancestor of that leaf, by both relations.

    KINASE is annotated only to "kinase signalling". It must come out carrying "signalling"
    (through is_a), "membrane signalling" (through part_of) and "process" (through both).
    """
    gaf = tmp_path / "ann.gaf"
    gaf.write_text(_gaf([("KINASE", "GO:0000004", "", "P")]))

    go = GOTerms(obo=ontology, annotations=gaf, min_genes=1, max_fraction=1.0, dim=None).fit()
    parents, namespaces = go._read_obo(ontology)
    assert namespaces["GO:0000004"] == "biological_process"
    assert set(parents["GO:0000004"]) == {"GO:0000002", "GO:0000003"}

    direct = go._read_gaf(gaf)
    assert direct == {"KINASE": {"GO:0000004"}}
    # The vector is multi-hot over kept terms; propagation shows up as more than one term set.
    vector = go.embed(["KINASE"])[0]
    assert vector.sum() >= 4, (
        "KINASE should carry kinase signalling, signalling, membrane signalling and process; "
        f"it carries {vector.sum()}"
    )


def test_two_genes_in_one_process_share_a_term_despite_different_depths(
    ontology: Path, tmp_path: Path
) -> None:
    """The reason propagation exists: a shallow and a deep annotation must still overlap.

    Without it, SHALLOW and DEEP share nothing and the layer reports them as unrelated.
    """
    gaf = tmp_path / "ann.gaf"
    gaf.write_text(
        _gaf([("SHALLOW", "GO:0000002", "", "P"), ("DEEP", "GO:0000004", "", "P")])
    )
    go = GOTerms(obo=ontology, annotations=gaf, min_genes=1, max_fraction=1.0, dim=None).fit()
    shallow, deep = go.embed(["SHALLOW", "DEEP"])
    assert float(np.dot(shallow, deep)) > 0, "the two genes share no term, so propagation is off"


def test_not_qualified_annotations_are_skipped(ontology: Path, tmp_path: Path) -> None:
    """A NOT annotation records that a gene is specifically NOT in a process.

    Counting it as membership inverts exactly the annotations a curator was most careful about.
    """
    gaf = tmp_path / "ann.gaf"
    gaf.write_text(
        _gaf(
            [
                ("YES", "GO:0000004", "", "P"),
                ("NO", "GO:0000004", "NOT|enables", "P"),
            ]
        )
    )
    go = GOTerms(obo=ontology, annotations=gaf, min_genes=1, max_fraction=1.0, dim=None)
    assert go._read_gaf(gaf) == {"YES": {"GO:0000004"}}


def test_obsolete_terms_are_dropped(ontology: Path) -> None:
    """A gene annotated to an obsolete term must not inherit a branch that no longer exists."""
    go = GOTerms(obo=ontology, annotations=ontology, min_genes=1, max_fraction=1.0, dim=None)
    parents, namespaces = go._read_obo(ontology)
    assert "GO:0000007" not in parents
    assert "GO:0000007" not in namespaces


def test_typedef_stanzas_are_not_read_as_terms(ontology: Path) -> None:
    """The file ends with a [Typedef]; reading its id as a term id would invent a GO term."""
    go = GOTerms(obo=ontology, annotations=ontology, min_genes=1, max_fraction=1.0, dim=None)
    parents, _ = go._read_obo(ontology)
    assert all(term.startswith("GO:") for term in parents)
    assert "part_of" not in parents


def test_namespaces_filter_both_the_gaf_and_the_terms(ontology: Path, tmp_path: Path) -> None:
    """Asking for molecular_function alone must not return biological_process terms."""
    gaf = tmp_path / "ann.gaf"
    gaf.write_text(
        _gaf([("GENE", "GO:0000004", "", "P"), ("GENE", "GO:0000006", "", "F")])
    )
    go = GOTerms(
        obo=ontology,
        annotations=gaf,
        namespaces=("molecular_function",),
        min_genes=1,
        max_fraction=1.0,
        dim=None,
    ).fit()
    # atp binding and its parent binding: two terms, no process terms.
    assert float(go.embed(["GENE"])[0].sum()) == 2


def test_a_gzipped_gaf_reads_the_same(ontology: Path, tmp_path: Path) -> None:
    """The real annotation file ships gzipped; the shipped form must not be a special case."""
    body = _gaf([("GENE", "GO:0000004", "", "P")])
    plain = tmp_path / "ann.gaf"
    plain.write_text(body)
    packed = tmp_path / "ann.gaf.gz"
    with gzip.open(packed, "wt") as handle:
        handle.write(body)

    go = GOTerms(obo=ontology, annotations=plain, min_genes=1, max_fraction=1.0, dim=None)
    assert go._read_gaf(plain) == go._read_gaf(packed)


def test_universal_terms_are_dropped(ontology: Path, tmp_path: Path) -> None:
    """A term annotating more than max_fraction of genes carries no information about any of them.

    Here every gene is annotated to the same leaf, so after propagation all four reachable terms
    annotate all ten genes. At the default ceiling nothing survives, and fit() must say so rather
    than hand back an empty layer that would score as "GO carries no signal".
    """
    gaf = tmp_path / "ann.gaf"
    gaf.write_text(_gaf([(f"G{i}", "GO:0000004", "", "P") for i in range(10)]))
    with pytest.raises(ValueError, match="no GO term annotates between"):
        GOTerms(obo=ontology, annotations=gaf, min_genes=1, dim=None).fit()


def test_a_term_annotating_every_gene_is_dropped_but_a_discriminating_one_is_kept(
    ontology: Path, tmp_path: Path
) -> None:
    """The ceiling must remove the constant term without removing the informative one.

    All ten genes reach "process"; only four reach "atp binding". At a ceiling of half, the first
    goes and the second stays, which is the whole point of the filter.
    """
    rows = [(f"G{i}", "GO:0000004", "", "P") for i in range(10)]
    rows += [(f"G{i}", "GO:0000006", "", "F") for i in range(4)]
    gaf = tmp_path / "ann.gaf"
    gaf.write_text(_gaf(rows))

    go = GOTerms(obo=ontology, annotations=gaf, min_genes=1, max_fraction=0.5, dim=None).fit()
    annotated = go.embed([f"G{i}" for i in range(10)])
    counts = annotated.sum(axis=0)
    assert annotated.shape[1] == 2, (
        "atp binding and binding should survive, the BP terms should not"
    )
    assert set(counts.tolist()) == {4.0}, (
        "both surviving terms annotate the four MF-annotated genes"
    )


def test_missing_files_fail_loudly(tmp_path: Path) -> None:
    """A silently empty layer reads as "GO carries no signal", which is a different claim."""
    with pytest.raises(FileNotFoundError, match="current.geneontology.org"):
        GOTerms(obo=tmp_path / "nope.obo", annotations=tmp_path / "nope.gaf").fit()

    with pytest.raises(ValueError, match="would embed nothing"):
        GOTerms().fit()


def test_embed_before_fit_is_an_error(ontology: Path) -> None:
    """Returning zeros would be indistinguishable from a gene with no annotation."""
    with pytest.raises(RuntimeError, match="not fitted"):
        GOTerms(obo=ontology, annotations=ontology).embed(["GENE"])
