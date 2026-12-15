"""Configuration: configs/default.yaml merged with an optional user YAML and explicit overrides."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _merge(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(DEFAULT.read_text())
    if path:
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    return _merge(cfg, overrides or {})
