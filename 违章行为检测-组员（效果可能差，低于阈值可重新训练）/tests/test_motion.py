"""运动突增检测单元测试。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.anomaly.motion import MotionBurstDetector  # noqa: E402


def test_motion_burst():
    det = MotionBurstDetector(thresh_mult=3.0, baseline=10, min_diff=3.0, cooldown=5)
    base = np.full((100, 100), 30, np.uint8)
    hits = []
    for i in range(40):
        img = base.copy()
        if 15 <= i <= 17:                 # 突增运动
            img[20:80, 20:80] = 220
        r = det.update(img)
        if r is not None:
            hits.append((i, round(r, 1)))
    assert hits, "未检出突增"
    assert hits[0][0] in (15, 16, 17), f"检出帧偏移: {hits}"
    print("  motion_burst ->", hits)


def test_no_burst_normal():
    det = MotionBurstDetector(thresh_mult=3.0, baseline=10, min_diff=3.0)
    base = np.full((100, 100), 30, np.uint8)
    hits = 0
    for i in range(30):
        img = base.copy()
        if 10 <= i <= 12:
            img[40:60, 40:60] = 60        # 轻微缓慢变化，不构成突增
        if det.update(img) is not None:
            hits += 1
    assert hits == 0, f"正常画面不应有突增, hits={hits}"
    print("  no_burst_normal -> OK")


if __name__ == "__main__":
    test_motion_burst()
    test_no_burst_normal()
    print("test_motion OK")
