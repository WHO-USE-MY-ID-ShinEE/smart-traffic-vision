"""运动突增：场景切换不应误报。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.anomaly.motion import MotionBurstDetector  # noqa: E402


def test_scene_cut_not_burst():
    det = MotionBurstDetector(thresh_mult=3.0, baseline=10, min_diff=3.0, cooldown=5, scene_cut_ratio=0.6)
    base = np.full((100, 100), 30, np.uint8)
    hits = []
    for i in range(30):
        if i == 15:
            img = np.full((100, 100), 200, np.uint8)   # 整幅场景切换
        else:
            img = base.copy()
            if 18 <= i <= 20:
                img[40:60, 40:60] = 60
        r = det.update(img)
        if r is not None:
            hits.append((i, round(r, 1)))
    assert not hits, f"场景切换不应报突增, hits={hits}"
    print("  scene_cut_not_burst -> OK")


if __name__ == "__main__":
    test_scene_cut_not_burst()
    print("test_motion_cut OK")
