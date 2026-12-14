"""Configuration loading: one YAML file, CLI overrides, resolved paths."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"

_MISSING = object()


def _get(mapping: Mapping[str, Any], dotted: str) -> Any:
    node: Any = mapping
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return _MISSING
        node = node[part]
    return node


def _set(mapping: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = mapping
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ValueError(f"cannot set {dotted!r}: {part!r} is not a mapping")
    node[parts[-1]] = value


def _coerce(text: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def load_config(
    path: Path | str = DEFAULT_CONFIG,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Load the YAML config and apply ``dotted.key=value`` overrides."""
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    config = copy.deepcopy(config)
    for key, value in (overrides or {}).items():
        _set(config, key, _coerce(value) if isinstance(value, str) else value)
    config["_root"] = str(ROOT)
    return config


def data_dir(config: Mapping[str, Any], key: str) -> Path:
    """Resolve ``data.raw_dir`` / ``data.processed_dir`` against the project root."""
    value = Path(str(_get(config, f"data.{key}")))
    return value if value.is_absolute() else ROOT / value


def get(config: Mapping[str, Any], dotted: str, default: Any = None) -> Any:
    value = _get(config, dotted)
    return default if value is _MISSING else value
