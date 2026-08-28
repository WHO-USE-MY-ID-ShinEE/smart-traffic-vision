"""规则引擎单元测试（合成轨迹，无需模型）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.config import Config  # noqa: E402
from src.violation.rules import RuleEngine  # noqa: E402
from src.violation.tracker import Track  # noqa: E402


def _base_cfg():
    return {
        "detection": {"vehicle_classes": [2]},
        "traffic_light": {"state_window": 5, "red_class": "red"},
        "red_light": {"enabled": True, "auto": False, "min_cross_speed": 3.0, "approaches": [
            {"id": "north", "stop_line": [[0, 250], [200, 250]], "light_roi": [0, 0, 0, 0],
             "direction": [0, -1]},
        ]},
        "wrong_way": {"enabled": True, "direction": [0, -1], "angle_threshold": 120,
                      "min_frames": 5, "min_displacement": 20.0},
        "accident": {"enabled": True, "overlap_iou": 0.5, "overlap_frames": 8,
                     "sudden_stop_speed": 1.0, "stop_frames": 20, "min_speed_before_stop": 5.0},
    }


def _make_track(tid, cls=2, name="car"):
    t = Track(tid, cls, name)
    t.hits = 100
    return t


def _move(track, x, y):
    track.centroids.append((x, y))
    track.boxes.append((x - 10, y - 10, x + 10, y + 10))


def test_wrong_way_manual():
    engine = RuleEngine(Config(_base_cfg()))
    t = _make_track(1)
    y = 100.0
    events = []
    for _ in range(8):
        y += 20.0
        _move(t, 100.0, y)
        events += engine.update(0, 0.0, [t], {})
    types = {e.type for e in events}
    assert "wrong_way" in types, f"应检出逆行, 实际 {types}"
    print("  wrong_way_manual ->", [e.meta for e in events if e.type == "wrong_way"])


def test_red_light_manual():
    engine = RuleEngine(Config(_base_cfg()))
    t = _make_track(2)
    events = []
    y = 220.0
    for _ in range(4):
        y += 20.0
        _move(t, 100.0, y)
        events += engine.update(0, 0.0, [t], {"north": [("red", 0.9)]})
    types = {e.type for e in events}
    assert "red_light" in types, f"应检出闯红灯, 实际 {types}"
    print("  red_light_manual ->", [e.meta for e in events if e.type == "red_light"])


def test_accident_collision():
    """两车先分开、后重叠并保持 -> 应判碰撞事故。"""
    engine = RuleEngine(Config(_base_cfg()))
    a = _make_track(1)
    b = _make_track(2)
    events = []
    # 分开阶段（出生时未重叠）
    bx = 200.0
    for _ in range(4):
        bx -= 30.0
        _move(a, 50.0, 50.0)
        _move(b, bx, 50.0)
        engine.update(0, 0.0, [a, b], {})
    # 到达重叠位置后保持重叠
    for _ in range(12):
        _move(a, 50.0, 50.0)
        _move(b, 50.0, 50.0)
        events += engine.update(0, 0.0, [a, b], {})
    types = {e.type for e in events}
    assert "accident" in types, f"应检出事故, 实际 {types}"
    metas = [e.meta for e in events if e.type == "accident"]
    assert any(m.get("reason") == "collision" for m in metas)
    print("  accident ->", metas)


def test_no_collision_same_vehicle_pair():
    """出生即重叠（如货车车头+货箱被重复检测）-> 不应判碰撞事故。"""
    engine = RuleEngine(Config(_base_cfg()))
    a = _make_track(1)
    b = _make_track(2)
    a.boxes = [(0, 0, 100, 100)]
    b.boxes = [(10, 10, 100, 100)]   # 出生即重叠
    a.centroids = [(50, 50)]
    b.centroids = [(55, 55)]
    events = []
    for _ in range(12):
        events += engine.update(0, 0.0, [a, b], {})
    coll = [e for e in events if e.type == "accident" and e.meta.get("reason") == "collision"]
    assert not coll, f"同一辆车重复检测不应判碰撞, 实际 {coll}"
    print("  no_collision_co_moving -> OK")


def _auto_cfg():
    return {
        "detection": {"vehicle_classes": [2]},
        "traffic_light": {"state_window": 5, "red_class": "red"},
        "red_light": {"enabled": False},
        "wrong_way": {"enabled": True, "direction": "auto", "warmup_frames": 3,
                      "angle_threshold": 120, "min_frames": 3, "min_displacement": 10.0},
        "accident": {"enabled": False},
    }


def test_wrong_way_auto_single_lane():
    """单向车道：多数车下行，一辆逆行（同一车道）应被标出。"""
    engine = RuleEngine(Config(_auto_cfg()))
    downs = [_make_track(i + 1) for i in range(6)]  # 下行
    up = _make_track(7)                              # 逆行（上行，且在同一车道）

    y = 0.0
    for _ in range(4):  # 预热
        y += 20.0
        for d in downs:
            _move(d, 100.0, y)
        engine.update(0, 0.0, downs, {})

    uy = 300.0
    events = []
    for _ in range(6):
        y += 20.0
        uy -= 20.0
        for d in downs:
            _move(d, 100.0, y)
        _move(up, 100.0, uy)
        events += engine.update(0, 0.0, downs + [up], {})

    wrong = [e for e in events if e.type == "wrong_way"]
    assert wrong, f"应检出逆行(auto), 实际 {[e.type for e in events]}"
    assert wrong[0].track_id == 7, f"逆行应是轨迹 7, 实际 {wrong[0].track_id}"
    print("  wrong_way_auto_single_lane ->", [e.meta for e in wrong])


def test_wrong_way_bidirectional():
    """双向车道：左道上行、右道下行，正常行驶不误报；左道一辆下行车应被标出。"""
    engine = RuleEngine(Config(_auto_cfg()))
    left_up = [_make_track(i + 1) for i in range(6)]   # 左道：上行
    right_down = [_make_track(10 + i) for i in range(6)]  # 右道：下行

    # 正常双向车流
    yl = 400.0
    yr = 0.0
    for _ in range(6):
        yl -= 20.0
        yr += 20.0
        for t in left_up:
            _move(t, 100.0, yl)
        for t in right_down:
            _move(t, 300.0, yr)
        ev = engine.update(0, 0.0, left_up + right_down, {})
        assert not [e for e in ev if e.type == "wrong_way"], "正常双向车流不应误报逆行"

    # 左道出现一辆下行车（逆行）
    wrong = _make_track(99)
    yw = 400.0
    events = []
    for _ in range(6):
        yl -= 20.0
        yr += 20.0
        yw += 20.0  # 下行，但位于左道(x=100)
        for t in left_up:
            _move(t, 100.0, yl)
        for t in right_down:
            _move(t, 300.0, yr)
        _move(wrong, 100.0, yw)
        events += engine.update(0, 0.0, left_up + right_down + [wrong], {})

    ww = [e for e in events if e.type == "wrong_way"]
    assert ww, f"双向车道应检出左道逆行, 实际 {[e.type for e in events]}"
    assert ww[0].track_id == 99, f"逆行应是轨迹 99, 实际 {ww[0].track_id}"
    print("  wrong_way_bidirectional ->", [e.meta for e in ww])


def test_red_light_auto():
    cfg = {
        "detection": {"vehicle_classes": [2]},
        "traffic_light": {"state_window": 5, "red_class": "red"},
        "red_light": {"enabled": True, "auto": True, "min_cross_speed": 3.0,
                      "approach_angle": 45, "min_frames": 3, "approaches": []},
        "wrong_way": {"enabled": False},
        "accident": {"enabled": False},
    }
    engine = RuleEngine(Config(cfg))
    t = _make_track(1)
    events = []
    y = 300.0
    for _ in range(5):
        y -= 20.0
        _move(t, 110.0, y)
        lights = {"auto": [("red", 0.9, (100.0, 0.0, 120.0, 20.0))]}
        events += engine.update(0, 0.0, [t], lights)
    types = {e.type for e in events}
    assert "red_light" in types, f"应检出闯红灯(auto), 实际 {types}"
    print("  red_light_auto ->", [e.meta for e in events if e.type == "red_light"])




def test_illegal_parking():
    """违停：场景整体在流动，但某辆车长时间静止，应被标出。"""
    cfg = {
        "detection": {"vehicle_classes": [2]},
        "traffic_light": {"state_window": 5, "red_class": "red"},
        "red_light": {"enabled": False},
        "wrong_way": {"enabled": False},
        "illegal_parking": {"enabled": True, "park_speed": 1.0, "park_frames": 5,
                             "moving_speed": 3.0, "flow_ratio": 0.3},
        "lane_crossing": {"enabled": False},
        "accident": {"enabled": False},
    }
    engine = RuleEngine(Config(cfg))
    parked = _make_track(1)
    moving = _make_track(2)
    events = []
    x = 0.0
    for _ in range(8):
        x += 10.0
        _move(parked, 100.0, 100.0)   # 长时间静止
        _move(moving, x, 200.0)       # 场景仍在流动
        events += engine.update(0, 0.0, [parked, moving], {})
    p = [e for e in events if e.type == "illegal_parking"]
    assert p, f"应检出违停, 实际 {[e.type for e in events]}"
    assert p[0].track_id == 1, f"违停应是轨迹 1, 实际 {p[0].track_id}"
    print("  illegal_parking ->", [e.meta for e in p])


def test_lane_crossing():
    """压实线/越线：水平车道中分线上，一辆车自上而下越过中线，应被标出。"""
    cfg = {
        "detection": {"vehicle_classes": [2]},
        "traffic_light": {"state_window": 5, "red_class": "red"},
        "red_light": {"enabled": False},
        "wrong_way": {"enabled": False, "direction": "auto", "warmup_frames": 3,
                       "angle_threshold": 120, "min_frames": 3, "min_displacement": 10.0},
        "illegal_parking": {"enabled": False},
        "lane_crossing": {"enabled": True, "min_speed": 3.0},
        "accident": {"enabled": False},
    }
    engine = RuleEngine(Config(cfg))
    hz = [_make_track(i + 1) for i in range(6)]

    # 预热：6 辆车水平向右行驶，建立“水平车道”模型（中分线为水平线）
    x = 0.0
    for _ in range(5):
        x += 10.0
        for t in hz:
            _move(t, x, 200.0)
        engine.update(0, 0.0, hz, {})

    # 一辆车从上方竖直向下穿越水平中线
    cross = _make_track(99)
    events = []
    y = 120.0
    for _ in range(6):
        x += 10.0
        y += 20.0
        for t in hz:
            _move(t, x, 200.0)
        _move(cross, 400.0, y)
        events += engine.update(0, 0.0, hz + [cross], {})

    lc = [e for e in events if e.type == "lane_crossing"]
    assert lc, f"应检出压实线/越线, 实际 {[e.type for e in events]}"
    assert lc[0].track_id == 99, f"越线应是轨迹 99, 实际 {lc[0].track_id}"
    print("  lane_crossing ->", [e.meta for e in lc])



def test_wrong_way_auto_large_minority():
    """半车道内有 40% 车同向行驶的方向，不应整片判逆行。"""
    cfg = {
        "detection": {"vehicle_classes": [2]},
        "traffic_light": {"state_window": 5, "red_class": "red"},
        "red_light": {"enabled": False},
        "wrong_way": {"enabled": True, "direction": "auto", "warmup_frames": 3,
                      "angle_threshold": 135, "min_frames": 3, "min_displacement": 10.0,
                      "minority_ratio": 0.3, "minority_angle": 60},
        "accident": {"enabled": False},
    }
    engine = RuleEngine(Config(cfg))
    ups = [_make_track(i + 1) for i in range(6)]      # 上行（主导 60%）
    downs = [_make_track(10 + i) for i in range(4)]   # 下行（40% 少数）
    y_up = 400.0
    y_dn = 0.0
    for _ in range(6):   # 预热
        y_up -= 20.0
        y_dn += 20.0
        for t in ups:
            _move(t, 100.0, y_up)
        for t in downs:
            _move(t, 100.0, y_dn)
        engine.update(0, 0.0, ups + downs, {})
    events = []
    for _ in range(6):
        y_up -= 20.0
        y_dn += 20.0
        for t in ups:
            _move(t, 100.0, y_up)
        for t in downs:
            _move(t, 100.0, y_dn)
        events += engine.update(0, 0.0, ups + downs, {})
    ww = [e for e in events if e.type == "wrong_way"]
    assert not ww, f"40% 同向车流不应判逆行, 实际 {len(ww)} 起"
    print("  wrong_way_large_minority -> OK")




def test_accident_sharp_turn():
    """车辆高速掉头（180° 急转）应立即检出 sharp_turn 事故。"""
    cfg = {
        "detection": {"vehicle_classes": [2]},
        "traffic_light": {"state_window": 5, "red_class": "red"},
        "red_light": {"enabled": False},
        "wrong_way": {"enabled": False},
        "accident": {"enabled": True, "overlap_iou": 0.5, "overlap_frames": 8,
                     "sudden_stop_speed": 1.0, "stop_frames": 20,
                     "min_speed_before_stop": 5.0,
                     "turn_angle": 100, "turn_min_speed": 12.0, "turn_frames": 1},
    }
    engine = RuleEngine(Config(cfg))
    t = _make_track(1)
    events = []
    x, y = 0.0, 100.0
    for _ in range(4):            # 向右高速行驶
        x += 12.0
        _move(t, x, y)
        engine.update(0, 0.0, [t], {})
    for _ in range(4):            # 突然反向 180°
        x -= 12.0
        _move(t, x, y)
        events += engine.update(0, 0.0, [t], {})
    turns = [e for e in events if e.type == "accident" and e.meta.get("reason") == "sharp_turn"]
    assert turns, f"应检出急转事故, 实际 {[e.meta for e in events if e.type=='accident']}"
    print("  sharp_turn ->", [e.meta for e in turns])




def test_lane_crossing_manual_line():
    """手工标定的实线线段：车辆轨迹跨过即判压实线（不依赖虚实线启发式）。"""
    cfg = {
        "detection": {"vehicle_classes": [2]},
        "traffic_light": {"state_window": 5, "red_class": "red"},
        "red_light": {"enabled": False},
        "wrong_way": {"enabled": False},
        "lane_crossing": {"enabled": True, "min_speed": 3.0, "lines": [[[0, 100], [200, 100]]]},
        "accident": {"enabled": False},
    }
    engine = RuleEngine(Config(cfg))
    t = _make_track(1)
    events = []
    y = 50.0
    for _ in range(6):
        y += 20.0
        _move(t, 100.0, y)
        events += engine.update(0, 0.0, [t], {})
    lc = [e for e in events if e.type == "lane_crossing"]
    assert lc, f"手工实线应检出压实线, 实际 {[e.type for e in events]}"
    assert lc[0].meta.get("mode") == "manual"
    print("  lane_crossing_manual ->", [e.meta for e in lc])




def test_collision_adjacent_distinct():
    """两车同向同速（初始判同一辆）→ 后车骤停导致前车追尾（速度分化）→ 应判碰撞。"""
    cfg = {
        "detection": {"vehicle_classes": [2]},
        "traffic_light": {"state_window": 5, "red_class": "red"},
        "red_light": {"enabled": False},
        "wrong_way": {"enabled": False},
        "accident": {"enabled": True, "overlap_iou": 0.45, "overlap_frames": 2,
                     "sudden_stop_speed": 1.0, "stop_frames": 20, "min_speed_before_stop": 5.0},
    }
    engine = RuleEngine(Config(cfg))
    a = _make_track(1)
    b = _make_track(2)
    events = []
    xa, xb = 50.0, 65.0
    for _ in range(3):                    # 两车同速同向（视为同一辆车）
        xa += 5.0
        xb += 5.0
        _move(a, xa, 50.0)
        _move(b, xb, 50.0)
        engine.update(0, 0.0, [a, b], {})
    for _ in range(8):                    # b 骤停，a 追尾（速度分化）
        xa += 5.0
        _move(a, xa, 50.0)
        _move(b, xb, 50.0)
        events += engine.update(0, 0.0, [a, b], {})
    coll = [e for e in events if e.type == "accident" and e.meta.get("reason") == "collision"]
    assert coll, f"速度分化后的追尾应判碰撞, 实际 {[e.type for e in events]}"
    print("  collision_adjacent_distinct -> OK")


if __name__ == "__main__":
    test_wrong_way_manual()
    test_red_light_manual()
    test_accident_collision()
    test_no_collision_same_vehicle_pair()
    test_accident_sharp_turn()
    test_collision_adjacent_distinct()
    test_wrong_way_auto_single_lane()
    test_wrong_way_bidirectional()
    test_wrong_way_auto_large_minority()
    test_red_light_auto()
    test_illegal_parking()
    test_lane_crossing()
    test_lane_crossing_manual_line()
    print("test_rules OK")