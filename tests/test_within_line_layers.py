"""The within-line runner's layer loader: it must touch each stored array exactly once."""

from __future__ import annotations

import numpy as np

from scripts.run_within_line import read_layer


def _layer(tmp_path, n: int = 50, dims: int = 4):
    path = tmp_path / "layer.npz"
    have = np.ones(n, dtype=bool)
    have[::7] = False
    np.savez_compressed(
        path,
        emb=np.arange(n * dims, dtype=np.float32).reshape(n, dims),
        genes=np.asarray([f"G{i}" for i in range(n)]),
        have=have,
    )
    return path, have


def test_the_mask_decides_which_genes_get_a_vector(tmp_path) -> None:
    path, have = _layer(tmp_path)
    loaded = read_layer(str(path))
    assert sorted(loaded) == sorted(f"G{i}" for i in range(len(have)) if have[i])
    assert loaded["G1"].tolist() == [4.0, 5.0, 6.0, 7.0]


def test_each_stored_array_is_fetched_exactly_once(tmp_path, monkeypatch) -> None:
    """The bug this guards is pure cost, so only a fetch count can catch it.

    Indexing a lazily loaded .npz re-decompresses the whole array, so building the dict with
    ``handle["emb"][row]`` inside the comprehension reads the embedding matrix once per gene.
    The result is identical, which is why it survived; the memory and the hours are not.
    """
    path, _ = _layer(tmp_path)
    real_load = np.load

    class Counting:
        def __init__(self, inner):
            self._inner = inner
            self.fetches: list[str] = []

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

        def __getitem__(self, key):
            self.fetches.append(key)
            return self._inner[key]

        def __getattr__(self, name):
            return getattr(self._inner, name)

    seen: list[Counting] = []

    def fake_load(*args, **kwargs):
        wrapper = Counting(real_load(*args, **kwargs))
        seen.append(wrapper)
        return wrapper

    monkeypatch.setattr(np, "load", fake_load)
    read_layer(str(path))
    assert len(seen) == 1
    assert sorted(seen[0].fetches) == ["emb", "genes", "have"]
