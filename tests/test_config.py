from pathlib import Path

import pytest

from geneflow.utils.config import Config, deep_merge, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_deep_merge_prefers_the_override():
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    out = deep_merge(base, {"a": {"y": 20}, "c": 4})
    assert out == {"a": {"x": 1, "y": 20}, "b": 3, "c": 4}
    assert base == {"a": {"x": 1, "y": 2}, "b": 3}  # not mutated


def test_config_attribute_access():
    cfg = Config({"model": {"latent_dim": 1280}})
    assert cfg.model.latent_dim == 1280


def test_default_training_config_resolves_its_includes():
    cfg = load_config(CONFIGS / "train" / "default.yaml")
    assert "defaults" not in cfg
    assert cfg.data.cell_lines.K562.n_perturbations == 2161
    assert cfg.model.velocity_field.depth == 6
    assert cfg.train.batch_size == 512


# --------------------------------------------------------------------------- latent cache key


def test_latent_key_follows_the_latent_space() -> None:
    """The three spaces are compared against each other; sharing a cache would void that."""
    from geneflow.utils.config import latent_cache_key

    cfg = {"model": {"latent_space": {"kind": "pca"}}}
    assert latent_cache_key(cfg) == "X_pca"
    assert latent_cache_key({"model": {"latent_space": {"kind": "vae"}}}) == "X_vae"


def test_latent_key_resolves_the_foundation_encoder_by_name() -> None:
    from geneflow.utils.config import latent_cache_key

    cfg = {"model": {"latent_space": {"kind": "foundation", "foundation": {"name": "se600m"}}}}
    assert latent_cache_key(cfg) == "X_se600m"


def test_an_explicit_key_is_honoured() -> None:
    from geneflow.utils.config import latent_cache_key

    cfg = {
        "data": {"latents": {"key": "X_uce"}},
        "model": {"latent_space": {"kind": "pca"}},
    }
    assert latent_cache_key(cfg) == "X_uce"


def test_unknown_latent_space_is_refused() -> None:
    from geneflow.utils.config import latent_cache_key

    with pytest.raises(KeyError, match="unknown latent space"):
        latent_cache_key({"model": {"latent_space": {"kind": "umap"}}})


def test_shipped_configs_resolve() -> None:
    from geneflow.utils.config import latent_cache_key, load_config

    for name in ("configs/train/default.yaml",):
        assert latent_cache_key(load_config(name)).startswith("X_")
