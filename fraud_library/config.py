"""Load configuration with safe defaults (PyYAML optional)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

_DEFAULT_PATH = Path(__file__).resolve().parent / "config.default.yaml"
_MERGED: dict[str, Any] | None = None


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)  # type: ignore[assignment]
        else:
            out[k] = v
    return out


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError as e:
        raise RuntimeError("Install pyyaml to load YAML config: pip install pyyaml") from e
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(path: Path | None = None) -> dict[str, Any]:
    """
    Load merged config. If path is set, it overrides default keys.
    """
    if path is not None and not path.is_file():
        raise FileNotFoundError(path)

    base = _load_yaml(_DEFAULT_PATH) if _DEFAULT_PATH.is_file() else {}
    if path is not None and path.is_file():
        user = _load_yaml(path)
        return _deep_merge(base, user)
    return base


def load_config_json_string(data: str) -> dict[str, Any]:
    """For tests: merge JSON object over defaults."""
    base = _load_yaml(_DEFAULT_PATH) if _DEFAULT_PATH.is_file() else {}
    return _deep_merge(base, json.loads(data))
