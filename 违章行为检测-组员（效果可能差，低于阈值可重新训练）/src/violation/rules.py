"""时空规则推理引擎：闯红灯 / 逆行 / 违停 / 压实线(越线) / 事故。

支持两种模式：
- 视频通用模式（默认）：无需手工标定场景，自动推断。
  * 逆行：自动推断车道方向（单向取主流；双向按左/右或上/下分半各推断），标出逆所在车道方向的车。
  * 闯红灯：检测到红灯且车辆持续朝红灯方向行驶（未减速）即判违规。
  * 压实线/越线：车辆越过两半车道之间的分界线。
- 手工标定模式：在 config 中配置 approaches（停止线/信号灯 ROI/方向）。
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Sequence

from ..common.config import Config
from ..common.geometry import angle_between, centroid, distance, iou, segments_intersect
from ..common.lane import line_solidity
from .event import ViolationEvent
from .tracker import Track


class TrafficLightEstimator:
    """基于逐帧检测结果估计信号灯状态（多数表决平滑）。"""

    def __init__(self, window: int = 5):
        self.window = max(1, int(window))
        self._history: deque[str] = deque(maxlen=self.window)
        self._last = "unknown"

    def update(self, detections: Sequence[tuple]) -> str:
        if detections:
            detections = sorted(detections, key=lambda x: x[1], reverse=True)
            self._last = detections[0][0]
        self._history.append(self._last)
        return self.estimate()

    def estimate(self) -> str:
        if not self._history:
            return "unknown"
        counts: dict[str, int] = {}
        for s in self._history:
            counts[s] = counts.get(s, 0) + 1
        return max(counts, key=counts.get)


class RuleEngine:
    def __init__(self, config: Config):
        self.cfg = config
        self.vehicle_classes = set(config.get("detection", {}).get("vehicle_classes", [2, 3, 5, 7]))
        self.red_cfg = config.get("red_light", {})
        self.wrong_cfg = config.get("wrong_way", {})
        self.park_cfg = config.get("illegal_parking", {})
        self.lane_cfg = config.get("lane_crossing", {})
        self.accident_cfg = config.get("accident", {})
        self.tl_cfg = config.get("traffic_light", {})
        self.red_class = self.tl_cfg.get("red_class", "red")

        self.frame_idx = 0
        self.timestamp = 0.0
        self._light_estimators: dict[str, TrafficLightEstimator] = {}
        self._reported: set[tuple] = set()

        self._wrong_count: dict[int, int] = defaultdict(int)
        self._red_count: dict[int, int] = defaultdict(int)
        self._park_count: dict[int, int] = defaultdict(int)
        self._stop_count: dict[int, int] = defaultdict(int)
        self._stop_max_speed: dict[int, float] = defaultdict(float)
        self._overlap_count: dict[tuple[int, int], int] = defaultdict(int)
        self._pair_same: dict[tuple[int, int], bool] = {}   # 是否“同一辆车”（出生重叠且始终刚性同速）
        self._turn_count: dict[int, int] = defaultdict(int)

        self._flow_samples: deque[tuple[float, float, float]] = deque(
            maxlen=int(self.wrong_cfg.get("flow_window", 150)))
        self._warmup_frames = int(self.wrong_cfg.get("warmup_frames", 30))
        self._lane_model = None

    def reset(self) -> None:
        self._reported.clear()
        self._wrong_count.clear()
        self._red_count.clear()
        self._park_count.clear()
        self._stop_count.clear()
        self._stop_max_speed.clear()
        self._overlap_count.clear()
        self._pair_same.clear()
        self._turn_count.clear()
        self._light_estimators.clear()
        self._flow_samples.clear()
        self._lane_model = None

    # ---------------- 主入口 ----------------
    def update(self, frame_idx: int, timestamp: float, tracks: list[Track],
               light_detections: dict[str, Sequence[tuple]], frame=None) -> list[ViolationEvent]:
        self.frame_idx = frame_idx
        self.timestamp = timestamp

        self._accumulate_flow(tracks)
        states = self.light_states(light_detections)

        events: list[ViolationEvent] = []
        if self.red_cfg.get("enabled", True):
            events.extend(self._check_red_light(tracks, states, light_detections))
        if self.wrong_cfg.get("enabled", True):
            events.extend(self._check_wrong_way(tracks))
        if self.park_cfg.get("enabled", True):
            events.extend(self._check_illegal_parking(tracks))
        if self.lane_cfg.get("enabled", True):
            events.extend(self._check_lane_crossing(tracks, frame))
        if self.accident_cfg.get("enabled", True):
            events.extend(self._check_accident(tracks))
        return events

    def light_states(self, light_detections: dict[str, Sequence[tuple]]) -> dict[str, str]:
        window = int(self.tl_cfg.get("state_window", 5))
        states: dict[str, str] = {}
        for approach_id, dets in light_detections.items():
            est = self._light_estimators.setdefault(approach_id, TrafficLightEstimator(window))
            states[approach_id] = est.update(dets)
        return states

    def _is_vehicle(self, track: Track) -> bool:
        return track.cls in self.vehicle_classes

    def _emit(self, type_: str, track_id: int | None, box, conf: float, **meta) -> ViolationEvent:
        return ViolationEvent(
            type=type_,
            frame_idx=self.frame_idx,
            timestamp=self.timestamp,
            track_id=track_id,
            bbox=list(box) if box else [],
            confidence=float(conf),
            meta=meta,
        )

    # ---------------- 车道方向推断 ----------------
    def _accumulate_flow(self, tracks: list[Track]) -> None:
        for t in tracks:
            if not self._is_vehicle(t):
                continue
            v = t.velocity(window=3)
            if math.hypot(v[0], v[1]) > 1.0:
                c = t.centroids[-1]
                self._flow_samples.append((c[0], c[1], math.atan2(v[1], v[0])))

    def _update_lane_model(self) -> bool:
        samples = list(self._flow_samples)
        if len(samples) < self._warmup_frames:
            self._lane_model = None
            return False
        ax = sum(math.cos(2.0 * a) for (_, _, a) in samples)
        ay = sum(math.sin(2.0 * a) for (_, _, a) in samples)
        if math.hypot(ax, ay) < 1e-6:
            self._lane_model = None
            return False
        axis = 0.5 * math.atan2(ay, ax)
        d1 = (math.cos(axis), math.sin(axis))
        d2 = (-d1[0], -d1[1])
        vertical = abs(math.sin(axis)) > abs(math.cos(axis))
        mid = (sum(x for (x, _, _) in samples) / len(samples),
               sum(y for (_, y, _) in samples) / len(samples))

        def half_dir(sub):
            if not sub:
                return None
            sx = sum(math.cos(a) for (_, _, a) in sub)
            sy = sum(math.sin(a) for (_, _, a) in sub)
            n = len(sub)
            R = math.hypot(sx, sy) / n
            if R < 0.5:
                return None
            mean = (sx / (n * R), sy / (n * R))
            return d1 if (mean[0] * d1[0] + mean[1] * d1[1]) >= 0 else d2

        self._lane_model = {"vertical": vertical, "mid": mid,
                            "dir_lo": None, "dir_hi": None, "d1": d1, "d2": d2}
        if vertical:
            self._lane_model["dir_lo"] = half_dir([s for s in samples if s[0] < mid[0]])
            self._lane_model["dir_hi"] = half_dir([s for s in samples if s[0] >= mid[0]])
        else:
            self._lane_model["dir_lo"] = half_dir([s for s in samples if s[1] < mid[1]])
            self._lane_model["dir_hi"] = half_dir([s for s in samples if s[1] >= mid[1]])
        return True

    def _allowed_direction(self, x: float, y: float):
        m = self._lane_model
        if m is None:
            return None
        if m["vertical"]:
            key = "dir_lo" if x < m["mid"][0] else "dir_hi"
        else:
            key = "dir_lo" if y < m["mid"][1] else "dir_hi"
        return m.get(key) or m.get("dir_lo") or m.get("dir_hi")

    # ---------------- 闯红灯 ----------------
    def _check_red_light(self, tracks, states, light_detections) -> list[ViolationEvent]:
        approaches = self.red_cfg.get("approaches", []) or []
        if approaches:
            return self._check_red_light_manual(tracks, states)
        if self.red_cfg.get("auto", True):
            return self._check_red_light_auto(tracks, light_detections.get("auto", []))
        return []

    def _check_red_light_manual(self, tracks, states) -> list[ViolationEvent]:
        events: list[ViolationEvent] = []
        min_speed = float(self.red_cfg.get("min_cross_speed", 3.0))
        for appr in self.red_cfg.get("approaches", []) or []:
            state = states.get(appr.get("id"), "unknown")
            if state != self.red_class:
                continue
            stop_line = appr.get("stop_line")
            if not stop_line or len(stop_line) < 2:
                continue
            a, b = tuple(stop_line[0]), tuple(stop_line[1])
            for t in tracks:
                if not self._is_vehicle(t) or len(t.centroids) < 2:
                    continue
                key = ("red_light", appr.get("id"), t.id)
                if key in self._reported:
                    continue
                p1, p2 = t.centroids[-2], t.centroids[-1]
                if segments_intersect(p1, p2, a, b) and distance(p1, p2) >= min_speed:
                    self._reported.add(key)
                    events.append(self._emit("red_light", t.id, t.last_box, 1.0,
                                             mode="manual", approach=appr.get("id"), light_state=state))
        return events

    def _check_red_light_auto(self, tracks, lights) -> list[ViolationEvent]:
        reds = [box for (name, _c, box) in lights if name == self.red_class]
        if not reds:
            self._red_count.clear()
            return []
        min_speed = float(self.red_cfg.get("min_cross_speed", 3.0))
        approach_angle = float(self.red_cfg.get("approach_angle", 45))
        min_frames = int(self.red_cfg.get("min_frames", 5))
        events: list[ViolationEvent] = []
        for t in tracks:
            if not self._is_vehicle(t) or len(t.centroids) < 2:
                continue
            v = t.velocity(window=3)
            speed = math.hypot(v[0], v[1])
            if speed < min_speed:
                self._red_count[t.id] = 0
                continue
            c = t.centroids[-1]
            nearest = min(reds, key=lambda b: distance(centroid(b), c))
            lc = centroid(nearest)
            to_light = (lc[0] - c[0], lc[1] - c[1])
            ang = angle_between(v, to_light)
            if ang <= approach_angle:
                self._red_count[t.id] += 1
            else:
                self._red_count[t.id] = 0
            if self._red_count[t.id] >= min_frames:
                key = ("red_light", "auto", t.id)
                if key not in self._reported:
                    self._reported.add(key)
                    events.append(self._emit("red_light", t.id, t.last_box, 1.0,
                                             mode="auto", approaching_red=True))
        return events

    # ---------------- 逆行 ----------------
    def _check_wrong_way(self, tracks: list[Track]) -> list[ViolationEvent]:
        angle_thr = float(self.wrong_cfg.get("angle_threshold", 120))
        min_frames = int(self.wrong_cfg.get("min_frames", 5))
        min_disp = float(self.wrong_cfg.get("min_displacement", 20.0))

        manual = self.wrong_cfg.get("direction", "auto")
        if manual != "auto":
            direction = tuple(manual)
            return self._check_wrong_way_dir(tracks, lambda t: direction,
                                             angle_thr, min_frames, min_disp)

        self._update_lane_model()
        def dir_for(t):
            c = t.centroids[-1]
            return self._allowed_direction(c[0], c[1])
        return self._check_wrong_way_dir(tracks, dir_for, angle_thr, min_frames, min_disp,
                                         auto_mode=True)

    def _minority_ratio(self, v, x, y, same_angle: float) -> float:
        """车辆速度方向在其所在半车道内的同向流量占比（0~1）。占比高=该方向常见，不是逆行。"""
        m = self._lane_model
        samples = list(self._flow_samples)
        if m is None or not samples:
            return 0.0
        if m["vertical"]:
            half = [s for s in samples if (s[0] < m["mid"][0]) == (x < m["mid"][0])]
        else:
            half = [s for s in samples if (s[1] < m["mid"][1]) == (y < m["mid"][1])]
        if not half:
            return 0.0
        ang_v = math.atan2(v[1], v[0])
        thr = math.radians(same_angle)
        n_same = sum(1 for (_, _, a) in half
                     if abs(((a - ang_v + math.pi) % (2.0 * math.pi)) - math.pi) <= thr)
        return n_same / len(half)

    def _check_wrong_way_dir(self, tracks, dir_for, angle_thr, min_frames, min_disp,
                             auto_mode: bool = False) -> list[ViolationEvent]:
        events: list[ViolationEvent] = []
        minority_thr = float(self.wrong_cfg.get("minority_ratio", 0.3))
        minority_angle = float(self.wrong_cfg.get("minority_angle", 60))
        for t in tracks:
            if not self._is_vehicle(t):
                continue
            direction = dir_for(t)
            if direction is None:
                self._wrong_count[t.id] = 0
                continue
            v = t.velocity(window=3)
            speed = math.hypot(v[0], v[1])
            if speed < 1e-3:
                self._wrong_count[t.id] = 0
                continue
            ang = angle_between(v, direction)
            if ang >= angle_thr:
                # auto 模式：被标方向若在其半车道内同向占比高，则不是逆行（避免整片误报）
                if auto_mode and self._minority_ratio(v, t.centroids[-1][0], t.centroids[-1][1],
                                                      minority_angle) >= minority_thr:
                    self._wrong_count[t.id] = 0
                    continue
                self._wrong_count[t.id] += 1
            else:
                self._wrong_count[t.id] = 0
            if self._wrong_count[t.id] >= min_frames and len(t.centroids) >= min_frames + 1:
                disp = distance(t.centroids[-1], t.centroids[-min_frames - 1])
                key = ("wrong_way", t.id)
                if disp >= min_disp and key not in self._reported:
                    self._reported.add(key)
                    meta = dict(angle=round(ang, 1), direction=list(direction))
                    if auto_mode:
                        meta["minority"] = round(
                            self._minority_ratio(v, t.centroids[-1][0], t.centroids[-1][1],
                                                 minority_angle), 2)
                    events.append(self._emit("wrong_way", t.id, t.last_box, 1.0, **meta))
        return events

    # ---------------- 违停 ----------------
    def _check_illegal_parking(self, tracks: list[Track]) -> list[ViolationEvent]:
        park_speed = float(self.park_cfg.get("park_speed", 1.0))
        park_frames = int(self.park_cfg.get("park_frames", 30))
        moving_speed = float(self.park_cfg.get("moving_speed", 3.0))
        flow_ratio = float(self.park_cfg.get("flow_ratio", 0.3))

        veh = [t for t in tracks if self._is_vehicle(t)]
        if not veh:
            return []
        n_moving = sum(1 for t in veh if math.hypot(*t.velocity(window=3)) > moving_speed)
        scene_flowing = (n_moving / len(veh)) >= flow_ratio

        events: list[ViolationEvent] = []
        for t in veh:
            speed = math.hypot(*t.velocity(window=3))
            if speed <= park_speed and scene_flowing:
                self._park_count[t.id] += 1
            else:
                self._park_count[t.id] = 0
            if self._park_count[t.id] >= park_frames:
                key = ("illegal_parking", t.id)
                if key not in self._reported:
                    self._reported.add(key)
                    events.append(self._emit("illegal_parking", t.id, t.last_box, 1.0,
                                             frames=self._park_count[t.id]))
        return events

    # ---------------- 压实线 / 越线 ----------------
    def _check_lane_crossing_manual(self, tracks: list[Track], lines) -> list[ViolationEvent]:
        """手工标定的实线线段：轨迹跨线即判压实线。"""
        events: list[ViolationEvent] = []
        min_speed = float(self.lane_cfg.get("min_speed", 3.0))
        for t in tracks:
            if not self._is_vehicle(t) or len(t.centroids) < 2:
                continue
            p1, p2 = t.centroids[-2], t.centroids[-1]
            if distance(p1, p2) < min_speed:
                continue
            for seg in lines:
                a, b = tuple(seg[0]), tuple(seg[1])
                if segments_intersect(p1, p2, a, b):
                    key = ("lane_crossing", t.id)
                    if key not in self._reported:
                        self._reported.add(key)
                        events.append(self._emit("lane_crossing", t.id, t.last_box, 1.0,
                                                 mode="manual", line=[list(a), list(b)]))
                    break
        return events

    def _check_lane_crossing(self, tracks: list[Track], frame=None) -> list[ViolationEvent]:
        # 手工标定的实线线段：车辆轨迹跨过任一线段即判压实线（可靠，不依赖虚实线启发式）
        manual_lines = self.lane_cfg.get("lines", []) or []
        if manual_lines:
            return self._check_lane_crossing_manual(tracks, manual_lines)
        if self.wrong_cfg.get("direction", "auto") != "auto":
            return []
        self._update_lane_model()
        m = self._lane_model
        if m is None:
            return []
        min_speed = float(self.lane_cfg.get("min_speed", 3.0))
        check_solid = bool(self.lane_cfg.get("check_solid", True))
        solid_thr = float(self.lane_cfg.get("solid_threshold", 0.7))
        vertical = m["vertical"]
        mid = m["mid"]
        events: list[ViolationEvent] = []
        for t in tracks:
            if not self._is_vehicle(t) or len(t.centroids) < 2:
                continue
            p1, p2 = t.centroids[-2], t.centroids[-1]
            crossed = ((p1[0] < mid[0]) != (p2[0] < mid[0])) if vertical else ((p1[1] < mid[1]) != (p2[1] < mid[1]))
            if not crossed or distance(p1, p2) < min_speed:
                continue
            # 虚实线区分：虚线/无标线 -> 合法变道，不判压实线
            if check_solid and frame is not None:
                cx = (p1[0] + p2[0]) / 2.0
                cy = (p1[1] + p2[1]) / 2.0
                sol = line_solidity(frame, cx, cy, vertical)
                if sol < solid_thr:
                    continue
            key = ("lane_crossing", t.id)
            if key not in self._reported:
                self._reported.add(key)
                events.append(self._emit("lane_crossing", t.id, t.last_box, 1.0,
                                         vertical=vertical,
                                         solidity=round(sol, 2) if (check_solid and frame is not None) else None))
        return events

    # ---------------- 事故 ----------------
    @staticmethod
    def _vel_similar(va, vb) -> bool:
        """两轨迹是否“刚性同速”（同一辆车：速度方向一致、大小接近；或两者都静止）。"""
        sa = math.hypot(*va)
        sb = math.hypot(*vb)
        if sa < 1.0 and sb < 1.0:
            return True
        if sa < 2.0 or sb < 2.0:
            return False
        if angle_between(va, vb) > 20.0:
            return False
        r = sa / sb if sb > 0 else 0.0
        return 0.7 <= r <= 1.4

    def _check_collision_pairs(self, veh, events, overlap_iou, overlap_frames) -> None:
        """两车包围盒重叠碰撞（默认关闭，货车/大车误报多）。"""
        for i in range(len(veh)):
            for j in range(i + 1, len(veh)):
                a, b = veh[i], veh[j]
                pair = (min(a.id, b.id), max(a.id, b.id))
                va = a.velocity(window=3)
                vb = b.velocity(window=3)
                if pair not in self._pair_same:
                    self._pair_same[pair] = (iou(a.last_box, b.last_box) >= overlap_iou
                                             and self._vel_similar(va, vb))
                elif not self._vel_similar(va, vb):
                    self._pair_same[pair] = False
                if iou(a.last_box, b.last_box) >= overlap_iou and not self._pair_same[pair]:
                    self._overlap_count[pair] += 1
                else:
                    self._overlap_count[pair] = 0
                if self._overlap_count[pair] >= overlap_frames:
                    key = ("accident", "collision", pair[0], pair[1])
                    if key not in self._reported:
                        self._reported.add(key)
                        events.append(self._emit("accident", None, a.last_box, 1.0,
                                                 reason="collision", involved=[a.id, b.id]))

    def _check_accident(self, tracks: list[Track]) -> list[ViolationEvent]:
        events: list[ViolationEvent] = []
        overlap_iou = float(self.accident_cfg.get("overlap_iou", 0.5))
        overlap_frames = int(self.accident_cfg.get("overlap_frames", 8))
        stop_speed = float(self.accident_cfg.get("sudden_stop_speed", 1.0))
        stop_frames = int(self.accident_cfg.get("stop_frames", 20))
        min_before = float(self.accident_cfg.get("min_speed_before_stop", 5.0))

        veh = [t for t in tracks if self._is_vehicle(t) and t.last_box is not None]

        # 框重叠碰撞：货车/大车路过即重叠，误报多；默认关闭，需要时 collision_enabled: true
        if self.accident_cfg.get("collision_enabled", True):
            self._check_collision_pairs(veh, events, overlap_iou, overlap_frames)

        for t in veh:
            v = t.velocity(window=3)
            speed = math.hypot(v[0], v[1])
            self._stop_max_speed[t.id] = max(self._stop_max_speed[t.id], speed)
            if self._stop_max_speed[t.id] >= min_before and speed <= stop_speed:
                self._stop_count[t.id] += 1
            else:
                self._stop_count[t.id] = 0
            if self._stop_count[t.id] >= stop_frames:
                key = ("accident", "stop", t.id)
                if key not in self._reported:
                    self._reported.add(key)
                    events.append(self._emit("accident", t.id, t.last_box, 1.0, reason="abnormal_stop"))

        # 急转：速度方向短时间内大幅变化（突发别车/穿出/急转）
        # 用 3 帧位移向量平滑，避免单帧检测抖动导致方向乱跳
        turn_angle = float(self.accident_cfg.get("turn_angle", 100))
        turn_min_speed = float(self.accident_cfg.get("turn_min_speed", 12.0))
        turn_frames = int(self.accident_cfg.get("turn_frames", 1))
        for t in veh:
            pts = t.centroids
            if len(pts) < 7:
                continue
            d1 = (pts[-4][0] - pts[-7][0], pts[-4][1] - pts[-7][1])
            d2 = (pts[-1][0] - pts[-4][0], pts[-1][1] - pts[-4][1])
            if math.hypot(*d1) / 3.0 < turn_min_speed or math.hypot(*d2) / 3.0 < turn_min_speed:
                self._turn_count[t.id] = 0
                continue
            ang = angle_between(d1, d2)
            if ang >= turn_angle:
                self._turn_count[t.id] += 1
            else:
                self._turn_count[t.id] = 0
            if self._turn_count[t.id] >= turn_frames:
                key = ("accident", "turn", t.id)
                if key not in self._reported:
                    self._reported.add(key)
                    events.append(self._emit("accident", t.id, t.last_box, 1.0,
                                             reason="sharp_turn", angle=round(ang, 1)))
        return events