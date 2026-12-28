"""An old-style categorical obs column must decode, or every effect is differenced wrongly.

GSE264667's HepG2 and Jurkat files store `obs/gene` as integer codes with the names in one
`obs/__categories/gene` list. Read as integers, the control label 'non-targeting' matches no cell
and the builder silently differences each perturbation against whatever it finds instead, so this
is checked rather than assumed.
"""

import h5py
import numpy as np
import pytest

from scripts.build_effects import _categorical


def _write(path, codes, categories, *, reference: bool):
    with h5py.File(path, "w") as handle:
        obs = handle.create_group("obs")
        column = obs.create_dataset("gene", data=np.asarray(codes, dtype=np.int32))
        names = np.asarray([c.encode() for c in categories])
        if reference:
            store = obs.create_dataset("gene_names", data=names)
            column.attrs["categories"] = store.ref
        else:
            obs.create_group("__categories").create_dataset("gene", data=names)
    return path


@pytest.mark.parametrize("reference", [True, False])
def test_legacy_codes_decode_to_names(tmp_path, reference):
    names = ["AARS", "ZW10", "non-targeting"]
    path = _write(tmp_path / "a.h5ad", [2, 0, 2, 1], names, reference=reference)
    values = _categorical(h5py.File(path, "r")["obs"], "gene")
    assert list(values) == ["non-targeting", "AARS", "non-targeting", "ZW10"]
    assert (values == "non-targeting").sum() == 2


def test_integer_column_with_no_categories_is_left_alone(tmp_path):
    path = tmp_path / "b.h5ad"
    with h5py.File(path, "w") as handle:
        handle.create_group("obs").create_dataset("gem_group", data=np.array([3, 3, 7]))
    values = _categorical(h5py.File(path, "r")["obs"], "gem_group")
    assert list(values) == ["3", "3", "7"]


def test_codes_beyond_the_category_list_stop_the_run(tmp_path):
    path = _write(tmp_path / "c.h5ad", [0, 9], ["AARS", "non-targeting"], reference=False)
    with pytest.raises(SystemExit, match="cannot be decoded"):
        _categorical(h5py.File(path, "r")["obs"], "gene")
