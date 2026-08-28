"""NYC TLC(黄色出租车)流量数据加载与聚合。

将 2024 全年行程按固定时间粒度聚合为"流量时间序列"，
作为智慧交通短时流量预测的数据源(替代自有路网流量)。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd


def load_month(path: Path) -> pd.DataFrame:
    """读取单月 parquet，仅保留上车时间列以节省内存。"""
    return pd.read_parquet(path, columns=["tpep_pickup_datetime"])


def build_series(root: str | Path, freq: str = "15min") -> pd.Series:
    """聚合全年上车记录为时间序列(每个 freq 时段的上车次数)。只保留 2024 年，剔除离群时间戳。"""
    root = Path(root)
    frames = [load_month(p) for p in sorted(root.glob("yellow_tripdata_2024-*.parquet"))]
    if not frames:
        raise FileNotFoundError(f"未找到 NYC TLC parquet: {root}")
    all_dt = pd.concat(frames, ignore_index=True)
    all_dt["tpep_pickup_datetime"] = pd.to_datetime(all_dt["tpep_pickup_datetime"])
    all_dt = all_dt[all_dt["tpep_pickup_datetime"].dt.year == 2024]
    counts = all_dt.set_index("tpep_pickup_datetime").resample(freq).size()
    return counts.asfreq(freq).fillna(0)


@lru_cache(maxsize=1)
def cached_series(root: str, freq: str = "15min") -> pd.Series:
    """带缓存的全年序列，供推理端重复调用。"""
    return build_series(root, freq)