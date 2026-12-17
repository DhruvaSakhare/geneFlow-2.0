from pathlib import Path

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
