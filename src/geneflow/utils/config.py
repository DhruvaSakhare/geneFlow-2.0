"""Configuration loading.

Configs are plain YAML files under ``configs/``. A config may include others via a top-level
``defaults`` list of paths relative to the including file, which are merged (deeply) in order,
with the including file winning on conflicts.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """A dict with attribute access, so ``cfg.model.latent_dim`` works as well as indexing."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:  # pragma: no cover - trivial
            raise AttributeError(name) from exc
        return Config(value) if isinstance(value, Mapping) else value

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base``; ``override`` wins on scalar conflicts."""
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> Config:
    """Load a YAML config, resolving its ``defaults`` includes.

    Args:
        path: Path to the YAML file.

    Returns:
        The merged configuration.
    """
    path = Path(path)
    with path.open() as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    merged: dict[str, Any] = {}
    for include in raw.pop("defaults", []) or []:
        merged = deep_merge(merged, load_config(path.parent / include))
    return Config(deep_merge(merged, raw))
