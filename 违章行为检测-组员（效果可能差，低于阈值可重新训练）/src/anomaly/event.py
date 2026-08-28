"""异常事件数据结构。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

ANOMALY_TYPES = ("congestion", "sudden_stop")


@dataclass
class AnomalyEvent:
    type: str                      # congestion / sudden_stop
    frame_idx: int
    timestamp: float               # 秒
    track_id: int | None = None    # sudden_stop 时为涉事车辆轨迹 id
    bbox: list[float] = field(default_factory=list)
    confidence: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
