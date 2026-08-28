"""违章识别引擎：视频读取 + 检测 + 跟踪 + 规则推理 + 结果输出。"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..common.config import Config
from ..common.logging import get_logger
from .detector import Detector
from .rules import RuleEngine
from .tracker import IoUTracker


def _is_light_like(box, frame_area: float, max_area_ratio: float = 0.02,
                 min_aspect: float = 0.3, max_aspect: float = 4.0,
                 frame_h: float = 0.0, max_center_y_ratio: float = 0.6) -> bool:
    """信号灯外形+位置过滤：排除广告牌/路边低处红色牌子误判为红灯。"""
    x1, y1, x2, y2 = (float(v) for v in box)
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    if w <= 0 or h <= 0 or frame_area <= 0:
        return False
    if (w * h) / frame_area > max_area_ratio:
        return False
    if frame_h > 0 and ((y1 + y2) / 2.0) > max_center_y_ratio * frame_h:
        return False
    aspect = w / h
    return min_aspect <= aspect <= max_aspect


def _in_roi(box, roi) -> bool:
    if not roi or list(roi) == [0, 0, 0, 0]:
        return True
    x1, y1, x2, y2 = (float(v) for v in roi)
    cx = (box[0] + box[2]) / 2.0
    cy = (box[1] + box[3]) / 2.0
    return x1 <= cx <= x2 and y1 <= cy <= y2


class ViolationEngine:
    def __init__(self, config: Config):
        self.cfg = config
        log_cfg = config.get("log", {})
        self.log = get_logger("violation", log_cfg.get("level", "INFO"))
        self.events_out = log_cfg.get("events_out", "outputs/violation_events.json")

        m = config["models"]
        d = config["detection"]
        self.vehicle_detector = Detector(
            m["vehicle"], device=m.get("device", ""),
            conf=d.get("vehicle_conf", 0.25), iou=d.get("iou", 0.45),
        )
        light_w = m.get("traffic_light", "")
        self.light_detector = (
            Detector(light_w, device=m.get("device", ""),
                     conf=d.get("light_conf", 0.25), iou=d.get("iou", 0.45))
            if light_w else None
        )
        self.vehicle_classes = set(d.get("vehicle_classes", [2, 3, 5, 7]))
        self.light_classes = set(d.get("light_classes", ["red", "green", "yellow"]))

        t = config["tracking"]
        self.tracker = IoUTracker(
            iou_threshold=float(t.get("iou_threshold", 0.3)),
            max_age=int(t.get("max_age", 30)),
            min_hits=int(t.get("min_hits", 3)),
        )
        self.rules = RuleEngine(config)
        self.approaches = list(config.get("red_light", {}).get("approaches", []) or [])

    # ---------------- 单帧处理 ----------------
    def process_frame(self, frame: np.ndarray, frame_idx: int, timestamp: float):
        dets = self.vehicle_detector.detect(frame, classes=sorted(self.vehicle_classes))
        veh_dets = [d for d in dets if d.cls in self.vehicle_classes]
        tracks = self.tracker.update(veh_dets)

        # 信号灯检测：有手工 approaches 按 ROI 分组；否则进入通用(auto)模式
        light_by_approach: dict[str, list] = {}
        if self.light_detector is not None:
            d_cfg = self.cfg["detection"]
            frame_area = frame.shape[0] * frame.shape[1]
            all_light = [d for d in self.light_detector.detect(
                frame, conf=d_cfg.get("light_conf", 0.25))
                if d.name in self.light_classes
                and _is_light_like(d.box, frame_area,
                                   float(d_cfg.get("light_max_area_ratio", 0.02)),
                                   float(d_cfg.get("light_min_aspect", 0.3)),
                                   float(d_cfg.get("light_max_aspect", 4.0)),
                                   frame.shape[0],
                                   float(d_cfg.get("light_max_center_y_ratio", 0.6)))]
            if self.approaches:
                for appr in self.approaches:
                    roi = appr.get("light_roi", [0, 0, 0, 0])
                    filtered = [d for d in all_light if _in_roi(d.box, roi)]
                    light_by_approach[appr.get("id")] = [(d.name, d.conf, d.box) for d in filtered]
            else:
                light_by_approach["auto"] = [(d.name, d.conf, d.box) for d in all_light]

        events = self.rules.update(frame_idx, timestamp, tracks, light_by_approach, frame=frame)
        return tracks, events

    # ---------------- 视频处理 ----------------
    def run(self, source: str | None = None, output: str | None = None,
            show: bool | None = None, max_frames: int | None = None,
            save_frames: bool | None = None, frames_out: str | None = None) -> list:
        cfg = self.cfg["video"]
        source = source if source is not None else cfg.get("source", "")
        output = output if output is not None else cfg.get("output", "outputs/violation_demo.mp4")
        show = show if show is not None else bool(cfg.get("show", False))
        max_frames = max_frames if max_frames is not None else int(cfg.get("max_frames", 0))
        save_frames = bool(cfg.get("save_frames", False)) if save_frames is None else save_frames
        frames_out = cfg.get("frames_out", "outputs/violation_frames") if frames_out is None else frames_out

        if source == "":
            raise ValueError("请在 config/violation.yaml 的 video.source 或 --source 参数指定视频路径/摄像头索引")

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise FileNotFoundError(f"无法打开视频源: {source}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        writer = None
        all_events: list = []
        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                timestamp = frame_idx / fps
                tracks, events = self.process_frame(frame, frame_idx, timestamp)
                all_events.extend(events)

                vis = self._draw(frame, tracks, events)
                if writer is None and output:
                    Path(output).parent.mkdir(parents=True, exist_ok=True)
                    h, w = vis.shape[:2]
                    writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if writer is not None:
                    writer.write(vis)
                if save_frames and events:
                    types = "_".join(sorted({e.type for e in events}))
                    name = f"frame_{frame_idx:06d}_{types}.jpg"
                    self._imwrite(str(Path(frames_out) / name), vis)
                if show:
                    cv2.imshow("violation", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_idx += 1
                if max_frames and frame_idx >= max_frames:
                    break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if show:
                cv2.destroyAllWindows()

        self._save_events(all_events)
        self.log.info("处理完成：共 %d 帧，检出违章 %d 起", frame_idx, len(all_events))
        for e in all_events:
            self.log.info("  [%s] frame=%d track=%s %s", e.type, e.frame_idx, e.track_id, e.meta)
        return all_events

    # ---------------- 可视化 / 保存 ----------------
    @staticmethod
    def _imwrite(path: str, img: np.ndarray) -> None:
        """中文路径安全的图片写入（cv2.imwrite 在 Windows 上不支持中文路径）。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(p.suffix or ".jpg", img)
        if ok:
            buf.tofile(str(p))

    def _draw(self, frame: np.ndarray, tracks, events) -> np.ndarray:
        vis = frame.copy()
        for t in tracks:
            box = t.last_box
            if box is None:
                continue
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, f"{t.name}#{t.id}", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        for e in events:
            if len(e.bbox) == 4:
                x1, y1, x2, y2 = (int(v) for v in e.bbox)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(vis, str(e.type), (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        return vis

    def _save_events(self, events) -> None:
        out = self.events_out
        if not out:
            return
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(
            json.dumps([e.to_dict() for e in events], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.log.info("违章事件已写入 %s", out)