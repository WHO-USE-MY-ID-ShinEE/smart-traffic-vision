from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


def _resolve_values(data: Any, base: Path) -> Any:
    if isinstance(data, dict):
        return {key: _resolve_values(value, base) for key, value in data.items()}
    if isinstance(data, list):
        return [_resolve_values(value, base) for value in data]
    if isinstance(data, str) and (data.startswith("./") or data.startswith(".\\")):
        return (base / data).resolve()
    return data


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_datasets_config() -> dict:
    cfg = load_yaml(CONFIG_DIR / "datasets.yaml")
    return _resolve_values(cfg, PROJECT_ROOT)


def load_tracking_config() -> dict:
    cfg = load_yaml(CONFIG_DIR / "tracking.yaml")
    return _resolve_values(cfg, PROJECT_ROOT)


def get_veri_config() -> dict:
    return load_datasets_config()["datasets"]["veri"]
