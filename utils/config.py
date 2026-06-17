from argparse import Namespace
from pathlib import Path
from typing import Any, Dict

import yaml


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def make_namespace(data: Dict[str, Any]) -> Namespace:
    result = {}
    for key, value in data.items():
        result[key] = make_namespace(value) if isinstance(value, dict) else value
    return Namespace(**result)


def load_config(path: str) -> Namespace:
    default_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    with default_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if path:
        with Path(path).open("r", encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    return make_namespace(cfg)

