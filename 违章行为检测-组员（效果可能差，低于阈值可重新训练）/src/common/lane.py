"""车道线辅助：区分实线/虚线（用于压实线判定）。"""
from __future__ import annotations

import cv2
import numpy as np


def line_solidity(frame, x: float, y: float, vertical: bool,
                  window: int = 30, line_half: int = 8,
                  bright_thresh: int = 160) -> float:
    """返回 (x, y) 处沿线条方向“连续亮线”占比（0~1）。

    vertical=True：线为竖线（左右分道），在 (x, y) 上下 window 像素内统计每行是否有亮线像素；
    vertical=False：线为横线（上下分道），统计每列。
    实线 ≈ 1.0；虚线有明显空隙（≈0.4~0.6）；无线/弱反光 ≈ 0（保守，不判压实线）。
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if vertical:
        x0 = max(0, int(x) - line_half)
        x1 = min(w, int(x) + line_half + 1)
        y0 = max(0, int(y) - window)
        y1 = min(h, int(y) + window + 1)
        if y1 - y0 < 5 or x1 - x0 < 2:
            return 0.0
        region = gray[y0:y1, x0:x1]
        row_bright = region.max(axis=1) > bright_thresh
        return float(row_bright.mean())
    else:
        y0 = max(0, int(y) - line_half)
        y1 = min(h, int(y) + line_half + 1)
        x0 = max(0, int(x) - window)
        x1 = min(w, int(x) + window + 1)
        if x1 - x0 < 5 or y1 - y0 < 2:
            return 0.0
        region = gray[y0:y1, x0:x1]
        col_bright = region.max(axis=0) > bright_thresh
        return float(col_bright.mean())
