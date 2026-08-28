"""异常事件启发式单元测试（合成轨迹，无需模型）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.config import Config  # noqa: E402
from src.anomaly.heuristics import AnomalyHeuristics  # noqa: E402
from src.violation.tracker import Track  # noqa: E402


def _make_track(tid, cls=2, name="car"):
    t = Track(tid, cls, name)
    t.hits = 100
    return t


def _move(track, x, y):
    track.centroids.append((x, y))
    track.boxes.append((x - 10, y - 10, x + 10, y + 10))


def _base_cfg():
    return {
        "detection": {"vehicle_classes": [2]},
        "congestion": {"enabled": True, "min_vehicles": 4, "low_speed": 2.0, "min_frames": 3},
        "sudden_stop": {"enabled": True, "high_speed": 8.0, "stop_speed": 1.0, "stop_frames": 3},
    }


def test_congestion():
    """多车且平均车速低 -> 拥堵。"""
    eng = AnomalyHeuristics(Config(_base_cfg()))
    cars = [_make_track(i + 1) for i in range(5)]
    events = []
    for _ in range(5):
        for t in cars:
            _move(t, 100.0, 100.0)   # 全部静止
        events += eng.update(0, 0.0, cars)
    types = {e.type for e in events}
    assert "congestion" in types, f"应检出拥堵, 实际 {types}"
    print("  congestion ->", [e.meta for e in events if e.type == "congestion"])


def test_sudden_stop():
    """先高速行驶后骤停 -> 异常减速/急停。"""
    eng = AnomalyHeuristics(Config(_base_cfg()))
    t = _make_track(1)
    events = []
    x = 0.0
    for _ in range(4):           # 高速行驶
        x += 10.0
        _move(t, x, 100.0)
        events += eng.update(0, 0.0, [t])
    for _ in range(5):           # 骤停
        _move(t, x, 100.0)
        events += eng.update(0, 0.0, [t])
    stops = [e for e in events if e.type == "sudden_stop"]
    assert stops, f"应检出急停, 实际 {[e.type for e in events]}"
    assert stops[0].track_id == 1
    print("  sudden_stop ->", [e.meta for e in stops])




def test_sudden_stop_suppressed_by_red():
    """红灯亮起时，正常停车不应被判为急停。"""
    eng = AnomalyHeuristics(Config(_base_cfg()))
    eng.set_red_light(True)
    t = _make_track(1)
    events = []
    x = 0.0
    for _ in range(4):           # 高速行驶
        x += 10.0
        _move(t, x, 100.0)
        events += eng.update(0, 0.0, [t])
    for _ in range(6):           # 红灯下停车
        _move(t, x, 100.0)
        events += eng.update(0, 0.0, [t])
    stops = [e for e in events if e.type == "sudden_stop"]
    assert not stops, f"红灯期间不应检出急停, 实际 {[e.type for e in events]}"
    print("  sudden_stop_red_suppress -> OK")


if __name__ == "__main__":
    test_congestion()
    test_sudden_stop()
    test_sudden_stop_suppressed_by_red()
    print("test_anomaly OK")
