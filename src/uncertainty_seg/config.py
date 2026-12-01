"""Load experiment configs: merge over the `base:` file, apply ISIC_DATA_ROOT, hash."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    """Read an experiment YAML and deep-merge it over the file named in its `base:` key.

    The base path is relative to the experiment file. If `ISIC_DATA_ROOT` is set,
    `data.root` takes its value.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base_name = cfg.pop("base", None)
    if base_name is not None:
        cfg = _deep_merge(load_config(path.parent / base_name), cfg)
    root = os.environ.get("ISIC_DATA_ROOT")
    if root:
        cfg.setdefault("data", {})["root"] = root
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    """SHA-256 of the config as canonical JSON (sorted keys, no spaces)."""
    text = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
