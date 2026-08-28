"""车道线虚实线检测单元测试（合成图像）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.common.lane import line_solidity  # noqa: E402


def test_solid_vertical():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, 48:53] = (255, 255, 255)          # 连续竖实线
    sol = line_solidity(img, 50, 50, True)
    assert sol > 0.8, f"实线 solidity={sol}"
    print(f"  solid vertical -> {sol:.2f}")


def test_dashed_vertical():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    for y0 in range(0, 100, 20):
        img[y0:y0 + 10, 48:53] = (255, 255, 255)   # 虚线：10 亮 10 空
    sol = line_solidity(img, 50, 50, True)
    assert sol < 0.7, f"虚线 solidity={sol}"
    print(f"  dashed vertical -> {sol:.2f}")


if __name__ == "__main__":
    test_solid_vertical()
    test_dashed_vertical()
    print("test_lane OK")
