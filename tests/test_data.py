import numpy as np
import pytest

from geneflow.data.preprocessing import normalise_counts
from geneflow.data.splits import ContextHeldOutSplit, SplitSpec

LINES = ["K562", "HEK293T", "HCT116", "Jurkat", "RPE1", "H1", "HepG2"]


def test_normalise_counts_hits_the_target_library_size():
    counts = np.random.poisson(5, size=(20, 50)).astype(np.float32)
    out = normalise_counts(counts, target_sum=1e4, log1p=False)
    assert np.allclose(out.sum(axis=1), 1e4, rtol=1e-4)


def test_normalise_counts_survives_empty_cells():
    counts = np.zeros((3, 10), dtype=np.float32)
    out = normalise_counts(counts)
    assert np.isfinite(out).all()


def test_split_spec_rejects_test_line_leakage():
    with pytest.raises(ValueError):
        SplitSpec(train_lines=["K562", "HepG2"], val_lines=["RPE1"], test_lines=["HepG2"])


def test_split_spec_accepts_a_clean_split():
    spec = SplitSpec(train_lines=LINES[:5], val_lines=[LINES[5]], test_lines=[LINES[6]])
    assert spec.test_lines == ["HepG2"]
    assert spec.held_out_genes == []


def test_context_split_keeps_all_lines():
    split = ContextHeldOutSplit(LINES)
    assert split.cell_lines == LINES
