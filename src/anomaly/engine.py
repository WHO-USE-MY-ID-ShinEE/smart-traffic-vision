"""异常事件检测引擎：视频读取 + 车辆检测 + 跟踪 + 启发式推理 + 告警输出。

复用 src/violation 的 Detector 与 IoUTracker，只做车辆检测即可完成巡检，
无需信号灯 / 车道标定。
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..common.config import Config
from ..common.logging import get_logger
from ..violation.detector import Detector
from ..violation.tracker import IoUTracker
from .event import AnomalyEvent  # noqa: E402
from .heuristics import AnomalyHeuristics
from .motion import MotionBurstDetector


class AnomalyEngine:
    def __init__(self, config: Config):
        self.cfg = config
        log_cfg = config.get("log", {})
        self.log = get_logger("anomaly", log_cfg.get("level", "INFO"))
        self.events_out = log_cfg.get("events_out", "outputs/anomaly_events.json")

        m = config["models"]
        d = config["detection"]
        self.vehicle_detector = Detector(
            m.get("vehicle", "yolov8n.pt"), device=m.get("device", ""),
            conf=d.get("vehicle_conf", 0.25), iou=d.get("iou", 0.45),
        )
        self.vehicle_classes = set(d.get("vehicle_classes", [2, 3, 5, 7]))

        t = config["tracking"]
        self.tracker = IoUTracker(
            iou_threshold=float(t.get("iou_threshold", 0.3)),
            max_age=int(t.get("max_age", 30)),
            min_hits=int(t.get("min_hits", 3)),
        )
        self.heuristics = AnomalyHeuristics(config)
        self._burst = MotionBurstDetector()

    # ---------------- 单帧处理 ---------------- 
    def process_frame(self, frame: np.ndarray, frame_idx: int, timestamp: float):
        dets = self.vehicle_detector.detect(frame, classes=sorted(self.vehicle_classes))
        veh_dets = [d for d in dets if d.cls in self.vehicle_classes]
        tracks = self.tracker.update(veh_dets)
        events = self.heuristics.update(frame_idx, timestamp, tracks)
        bval = self._burst.update(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if bval is not None:
            events.append(AnomalyEvent(type="impact_burst", frame_idx=frame_idx,
                                       timestamp=timestamp, confidence=1.0,
                                       meta={"diff": round(bval, 2)}))
        return tracks, events

    # ---------------- 视频处理 ---------------- 
    def run(self, source: str | None = None, output: str | None = None,
            show: bool | None = None, max_frames: int | None = None,
            save_frames: bool | None = None, frames_out: str | None = None) -> list:
        cfg = self.cfg["video"]
        source = source if source is not None else cfg.get("source", "")
        output = output if output is not None else cfg.get("output", "outputs/anomaly_demo.mp4")
        show = show if show is not None else bool(cfg.get("show", False))
        max_frames = max_frames if max_frames is not None else int(cfg.get("max_frames", 0))
        save_frames = bool(cfg.get("save_frames", False)) if save_frames is None else save_frames
        frames_out = cfg.get("frames_out", "outputs/anomaly_frames") if frames_out is None else frames_out

        if source == "":
            raise ValueError("请在 config/anomaly.yaml 的 video.source 或 --source 参数指定视频路径/摄像头索引")
        self._burst.reset()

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
                    cv2.imshow("anomaly", vis)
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
        self.log.info("巡检完成：共 %d 帧，检出异常 %d 起", frame_idx, len(all_events))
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
        self.log.info("异常事件已写入 %s", out)
