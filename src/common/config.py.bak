"""YAML 配置加载工具：支持 ${root} 占位符展开与属性访问。"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

_VAR_RE = re.compile(r"\$\{([^}]+)\}")


def _expand(value: Any, env: dict[str, str]) -> Any:
    if isinstance(value, str):
        return _VAR_RE.sub(lambda m: env.get(m.group(1), ""), value)
    if isinstance(value, dict):
        return {k: _expand(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, env) for v in value]
    return value


def load_yaml(path: str | os.PathLike) -> dict:
    """加载 YAML 并展开 ${var} 引用（变量来自环境变量与文档根 root）。"""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    env = dict(os.environ)
    if isinstance(raw, dict):
        env["root"] = str(raw.get("root", ""))
    return _expand(raw, env)


class Config:
    """dict 的轻量封装，支持点号/下标访问，并递归包装嵌套结构。"""

    def __init__(self, data: dict):
        object.__setattr__(self, "_data", data)

    def __getattr__(self, name: str) -> Any:
        data = object.__getattribute__(self, "_data")
        if name in data:
            return _wrap(data[name])
        raise AttributeError(f"no such config key: {name}")

    def __getitem__(self, key: str) -> Any:
        return _wrap(self._data[key])

    def get(self, key: str, default: Any = None) -> Any:
        return _wrap(self._data.get(key, default))

    def as_dict(self) -> dict:
        return self._data


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return Config(value)
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def project_root() -> Path:
    """返回项目根目录（src/common/config.py 的上两级）。"""
    return Path(__file__).resolve().parents[2]