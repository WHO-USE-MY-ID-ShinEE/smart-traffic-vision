"""帧间运动能量突增检测：用于碰撞/翻车瞬间的快速异常发现（检测无关）。"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class MotionBurstDetector:
    """检测画面运动能量相对基线突增（碰撞/翻车瞬间）。

    输入逐帧灰度图，返回该帧帧间平均差；若为突增则返回 diff 值，否则返回 None。
    """

    def __init__(self, thresh_mult: float = 3.0, baseline: int = 15,
                 min_diff: float = 3.0, cooldown: int = 30,
                 scene_cut_ratio: float = 0.6):
        self.thresh_mult = thresh_mult
        self.baseline_n = max(5, int(baseline))
        self.min_diff = min_diff
        self.cooldown_frames = cooldown
        self.scene_cut_ratio = scene_cut_ratio   # 整幅画面变化比例超过该值=切镜头，非撞击
        self.reset()

    def reset(self) -> None:
        self._hist: deque[float] = deque(maxlen=self.baseline_n)
        self._prev: np.ndarray | None = None
        self._cooldown = 0
        self.burst_count = 0

    def update(self, gray: np.ndarray) -> float | None:
        if self._prev is None:
            self._prev = gray
            return None
        diff_img = cv2.absdiff(self._prev, gray)
        d = float(diff_img.mean())
        hi = float((diff_img > 12).mean())
        self._prev = gray
        if hi > self.scene_cut_ratio:
            # 整幅画面骤变 = 切镜头/场景切换，不是撞击：重置基线，不报
            self._hist.clear()
            return None
        burst = False
        if len(self._hist) >= 5 and self._cooldown <= 0:
            base = sum(self._hist) / len(self._hist)
            if d > max(self.min_diff, base * self.thresh_mult):
                burst = True
                self.burst_count += 1
                self._cooldown = self.cooldown_frames
        self._hist.append(d)
        if self._cooldown > 0:
            self._cooldown -= 1
        return d if burst else None
