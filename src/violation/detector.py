"""基于 Ultralytics YOLO 的目标检测器封装。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2
    cls: int
    name: str
    conf: float


def _area(box) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _inter_area(a, b) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def suppress_contained(dets: list["Detection"], contain_ratio: float = 0.6) -> list["Detection"]:
    """去掉被更大框高比例包含的重复检测（如货车车头+货箱各出一个框）。"""
    kept: list[Detection] = []
    for d in sorted(dets, key=lambda x: _area(x.box), reverse=True):
        a = _area(d.box)
        if a <= 0:
            continue
        if any(_inter_area(d.box, k.box) / a > contain_ratio for k in kept):
            continue
        kept.append(d)
    return kept


class Detector:
    """惰性加载的 YOLO 检测器。"""

    def __init__(self, weights: str, device: str = "", conf: float = 0.25, iou: float = 0.45):
        self.weights = weights
        self.device = device or None
        self.conf = conf
        self.iou = iou
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from ultralytics import YOLO  # 延迟导入，便于无权重环境下的单元测试
            self._model = YOLO(self.weights)
        return self._model

    def detect(self, frame: np.ndarray, classes: Sequence[int] | None = None,
               conf: float | None = None, half: bool = False) -> list[Detection]:
        results = self.model.predict(
            frame,
            conf=self.conf if conf is None else conf,
            iou=self.iou,
            classes=list(classes) if classes else None,
            device=self.device,
            verbose=False,
            half=half,
        )
        dets: list[Detection] = []
        for r in results:
            names = r.names
            for box in r.boxes:
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                cls = int(box.cls[0].item())
                confv = float(box.conf[0].item())
                dets.append(Detection((x1, y1, x2, y2), cls, str(names.get(cls, cls)), confv))
        return dets