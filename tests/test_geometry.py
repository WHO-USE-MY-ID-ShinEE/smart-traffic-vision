"""几何工具单元测试（无需第三方模型依赖）。"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.geometry import (  # noqa: E402
    angle_between, centroid, distance, iou, point_in_polygon, segments_intersect,
)


def test_iou():
    assert abs(iou((0, 0, 10, 10), (0, 0, 10, 10)) - 1.0) < 1e-9
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(iou((0, 0, 10, 10), (5, 5, 15, 15)) - 25 / 175) < 1e-9


def test_centroid_distance():
    assert centroid((0, 0, 10, 10)) == (5.0, 5.0)
    assert abs(distance((0, 0), (3, 4)) - 5.0) < 1e-9


def test_point_in_polygon():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), square)
    assert not point_in_polygon((20, 5), square)


def test_segments_intersect():
    assert segments_intersect((0, 0), (10, 10), (0, 10), (10, 0))
    assert not segments_intersect((0, 0), (10, 0), (0, 10), (10, 20))


def test_angle_between():
    assert abs(angle_between((0, -1), (0, 1)) - 180.0) < 1e-6
    assert abs(angle_between((1, 0), (1, 0))) < 1e-6
    assert abs(angle_between((1, 0), (0, 1)) - 90.0) < 1e-6


if __name__ == "__main__":
    test_iou()
    test_centroid_distance()
    test_point_in_polygon()
    test_segments_intersect()
    test_angle_between()
    print("test_geometry OK")