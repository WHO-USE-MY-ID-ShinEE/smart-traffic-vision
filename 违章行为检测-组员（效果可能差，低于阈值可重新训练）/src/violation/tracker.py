"""轻量 IoU 单摄像头跟踪器。"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..common.geometry import centroid, iou
from .detector import Detection


@dataclass
class Track:
    id: int
    cls: int
    name: str
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    boxes: list[tuple] = field(default_factory=list)
    centroids: list[tuple] = field(default_factory=list)

    def update(self, box: tuple, name: str | None = None, cls: int | None = None) -> None:
        self.boxes.append(box)
        self.centroids.append(centroid(box))
        self.hits += 1
        self.age += 1
        self.time_since_update = 0
        if name is not None:
            self.name = name
        if cls is not None:
            self.cls = cls

    def mark_missed(self) -> None:
        self.age += 1
        self.time_since_update += 1

    @property
    def last_box(self):
        return self.boxes[-1] if self.boxes else None

    @property
    def last_centroid(self):
        return self.centroids[-1] if self.centroids else None

    def velocity(self, window: int = 3) -> tuple[float, float]:
        """最近 window 帧的平均速度向量（像素/帧）。"""
        pts = self.centroids[-(window + 1):]
        if len(pts) < 2:
            return (0.0, 0.0)
        dx = pts[-1][0] - pts[0][0]
        dy = pts[-1][1] - pts[0][1]
        n = len(pts) - 1
        return (dx / n, dy / n)


class IoUTracker:
    """按 IoU 贪心匹配检测框与轨迹，创建/淘汰轨迹。"""

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 30, min_hits: int = 3):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self._next_id = 1
        self.tracks: list[Track] = []

    def update(self, detections: list[Detection]) -> list[Track]:
        unmatched = list(detections)
        for track in self.tracks:
            track.mark_missed()
            if not unmatched or track.last_box is None:
                continue
            best_iou = 0.0
            best_idx = -1
            for i, det in enumerate(unmatched):
                v = iou(track.last_box, det.box)
                if v > best_iou:
                    best_iou = v
                    best_idx = i
            if best_iou >= self.iou_threshold:
                det = unmatched.pop(best_idx)
                track.update(det.box, det.name, det.cls)

        for det in unmatched:
            t = Track(self._next_id, det.cls, det.name)
            t.update(det.box, det.name, det.cls)
            self.tracks.append(t)
            self._next_id += 1

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return self.active_tracks

    @property
    def active_tracks(self) -> list[Track]:
        """轨迹稳定（命中足够帧）且本帧有更新的轨迹。"""
        return [t for t in self.tracks if t.hits >= self.min_hits and t.time_since_update == 0]