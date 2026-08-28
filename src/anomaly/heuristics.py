"""异常事件启发式推理：拥堵（车流密度）/ 急停（异常减速）。

不依赖训练，只依赖车辆检测 + 跟踪轨迹：
- congestion：画面内车辆多且平均车速低，持续若干帧 → 拥堵。
- sudden_stop：某辆车此前速度较高，随后骤停并持续若干帧 → 异常减速/急停（疑似事故）。
"""
from __future__ import annotations

import math
from collections import defaultdict

from ..common.config import Config
from ..common.geometry import distance, iou
from ..violation.tracker import Track
from .event import AnomalyEvent


class AnomalyHeuristics:
    def __init__(self, config: Config):
        self.cfg = config
        self.vehicle_classes = set(config.get("detection", {}).get("vehicle_classes", [2, 3, 5, 7]))
        self.congestion_cfg = config.get("congestion", {})
        self.stop_cfg = config.get("sudden_stop", {})
        self.frame_idx = 0
        self.timestamp = 0.0

        self._stop_count: dict[int, int] = defaultdict(int)
        self._stop_max_speed: dict[int, float] = defaultdict(float)
        self._congestion_count = 0
        self._congestion_active = False
        self._reported: set[tuple] = set()
        self._red_frames = 0   # 红灯抑制计数（>0 表示刚检测到红灯，抑制急停误报）

    def reset(self) -> None:
        self._stop_count.clear()
        self._stop_max_speed.clear()
        self._congestion_count = 0
        self._congestion_active = False
        self._reported.clear()
        self._red_frames = 0

    def _is_vehicle(self, track: Track) -> bool:
        return track.cls in self.vehicle_classes

    def update(self, frame_idx: int, timestamp: float, tracks: list[Track]) -> list[AnomalyEvent]:
        self.frame_idx = frame_idx
        self.timestamp = timestamp
        events: list[AnomalyEvent] = []
        if self.congestion_cfg.get("enabled", True):
            events.extend(self._check_congestion(tracks))
        if self.stop_cfg.get("enabled", True):
            events.extend(self._check_sudden_stop(tracks))
        return events

    # ---------------- 红灯抑制（供合并巡检传入信号灯状态） ---------------- 
    def set_red_light(self, active: bool) -> None:
        """红灯亮起时调用（含之后 suppress_red_frames 帧），抑制正常停车被误判为急停。"""
        if active:
            self._red_frames = int(self.stop_cfg.get("suppress_red_frames", 10))
        elif self._red_frames > 0:
            self._red_frames -= 1

    @property
    def red_light_active(self) -> bool:
        return self._red_frames > 0

    # ---------------- 拥堵 ---------------- 
    def _check_congestion(self, tracks: list[Track]) -> list[AnomalyEvent]:
        min_vehicles = int(self.congestion_cfg.get("min_vehicles", 6))
        low_speed = float(self.congestion_cfg.get("low_speed", 2.0))
        min_frames = int(self.congestion_cfg.get("min_frames", 15))

        veh = [t for t in tracks if self._is_vehicle(t)]
        events: list[AnomalyEvent] = []
        if len(veh) < min_vehicles:
            self._congestion_count = 0
            self._congestion_active = False
            return events

        speeds = [math.hypot(*t.velocity(window=3)) for t in veh]
        avg_speed = sum(speeds) / len(speeds) if speeds else 0.0
        if avg_speed <= low_speed:
            self._congestion_count += 1
        else:
            self._congestion_count = 0
            self._congestion_active = False

        if self._congestion_count >= min_frames and not self._congestion_active:
            self._congestion_active = True
            events.append(self._emit("congestion", None, None, 1.0,
                                     vehicles=len(veh), avg_speed=round(avg_speed, 2)))
        return events

    # ---------------- 急停 / 异常减速 ---------------- 
    def _check_sudden_stop(self, tracks: list[Track]) -> list[AnomalyEvent]:
        # 红灯期间（含短暂后效）正常停车不算异常急停
        if self.red_light_active:
            self._stop_count.clear()
            self._stop_max_speed.clear()
            return []
        high_speed = float(self.stop_cfg.get("high_speed", 8.0))
        stop_speed = float(self.stop_cfg.get("stop_speed", 1.0))
        stop_frames = int(self.stop_cfg.get("stop_frames", 15))

        veh = [t for t in tracks if self._is_vehicle(t) and t.last_box is not None]
        events: list[AnomalyEvent] = []
        for t in veh:
            speed = math.hypot(*t.velocity(window=3))
            self._stop_max_speed[t.id] = max(self._stop_max_speed[t.id], speed)
            if self._stop_max_speed[t.id] >= high_speed and speed <= stop_speed:
                self._stop_count[t.id] += 1
            else:
                self._stop_count[t.id] = 0
            if self._stop_count[t.id] >= stop_frames:
                key = ("sudden_stop", t.id)
                if key not in self._reported:
                    self._reported.add(key)
                    events.append(self._emit(
                        "sudden_stop", t.id, t.last_box, 1.0,
                        max_speed=round(self._stop_max_speed[t.id], 2),
                        stop_frames=self._stop_count[t.id],
                    ))
        return events

    # ---------------- 帧级异常得分（用于 AUC 评估 / 排序） ---------------- 
    def score(self, tracks: list[Track]) -> float:
        """返回 0~1 的帧级异常得分（事故后时序定位）。

        特征：急停占比、静止占比、运动骤降(相对历史高位)、碰撞重叠、
        静止车辆绝对聚集数、车流密度与低速程度。事故后车辆普遍"由动转停"，
        故强调 sudden_frac / drop_mean / stop_frac。
        """
        veh = [t for t in tracks if self._is_vehicle(t)]
        if not veh:
            return 0.0
        min_vehicles = int(self.congestion_cfg.get("min_vehicles", 6))
        low_speed = float(self.congestion_cfg.get("low_speed", 2.0))
        stop_speed = float(self.stop_cfg.get("stop_speed", 1.0))
        high_speed = float(self.stop_cfg.get("high_speed", 8.0))

        speeds = [math.hypot(*t.velocity(window=3)) for t in veh]
        avg = sum(speeds) / len(speeds)
        stopped = sum(1 for sp in speeds if sp <= stop_speed)

        # 急停：此前快速移动、当前静止的车辆占比（事故后最典型）
        sudden = 0
        for t in veh:
            sp = math.hypot(*t.velocity(window=3))
            if sp <= stop_speed:
                pts = t.centroids
                if len(pts) >= 4:
                    recent = pts[-6:]
                    fast = any(
                        distance(recent[k], recent[k + 2]) >= high_speed * 2
                        for k in range(0, len(recent) - 2)
                    )
                    if fast:
                        sudden += 1
        sudden_frac = sudden / len(veh)
        stop_frac = stopped / len(veh)

        # 运动骤降：车辆近期速度相对历史高位的下降比例（事故后车流被卡住）
        drops = []
        for t in veh:
            pts = t.centroids
            if len(pts) < 6:
                continue
            sp = math.hypot(*t.velocity(window=3))
            hs = [distance(pts[k], pts[k + 2]) for k in range(0, len(pts) - 2)]
            hist_max = max(hs) if hs else 0.0
            if hist_max >= high_speed:
                drops.append(max(0.0, min(1.0, (hist_max - sp) / (hist_max + 1e-4))))
        drop_mean = sum(drops) / len(drops) if drops else 0.0

        # 静止车辆绝对聚集数（>=3 辆停住基本可断定异常）
        stopped_cluster = min(1.0, stopped / 3.0)

        # 碰撞重叠：任意两车包围盒最大 IoU
        boxes = [t.last_box for t in veh if t.last_box is not None]
        max_iou = 0.0
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                max_iou = max(max_iou, iou(boxes[i], boxes[j]))
        overlap = min(1.0, max_iou * 2.0)

        density = min(1.0, len(veh) / (2.0 * min_vehicles))
        slow = 1.0 if avg <= low_speed else max(0.0, 1.0 - (avg - low_speed) / 10.0)

        score = (0.30 * sudden_frac + 0.20 * stop_frac + 0.20 * drop_mean
                 + 0.10 * overlap + 0.08 * stopped_cluster
                 + 0.12 * (0.5 * density + 0.5 * slow))
        return round(min(1.0, score), 4)

    def _emit(self, type_: str, track_id: int | None, box, conf: float, **meta) -> AnomalyEvent:
        return AnomalyEvent(
            type=type_,
            frame_idx=self.frame_idx,
            timestamp=self.timestamp,
            track_id=track_id,
            bbox=list(box) if box else [],
            confidence=float(conf),
            meta=meta,
        )
