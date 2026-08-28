"""违章事件数据结构。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

VIOLATION_TYPES = ("red_light", "wrong_way", "illegal_parking", "lane_crossing", "accident")


@dataclass
class ViolationEvent:
    type: str                      # red_light / wrong_way / illegal_parking / lane_crossing / accident
    frame_idx: int
    timestamp: float               # 秒
    track_id: int | None = None    # 涉及轨迹（事故可能为多车）
    bbox: list[float] = field(default_factory=list)
    confidence: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)