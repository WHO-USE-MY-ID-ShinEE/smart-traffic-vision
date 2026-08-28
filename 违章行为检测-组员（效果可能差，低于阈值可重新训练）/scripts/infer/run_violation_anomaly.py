"""步骤 2（信号灯）+ 步骤 6（违章）+ 步骤 7（异常）合并巡检：单遍检测/跟踪同时跑。

共享同一车辆检测器与 IoU 跟踪器，每帧只检测一次，把轨迹同时喂给：
  - RuleEngine（src/violation）：闯红灯/逆行/违停/压实线/事故
  - AnomalyHeuristics（src/anomaly）：拥堵/急停
事件写入统一 JSON（带 source 字段区分 violation/anomaly）。支持 --interval-seconds 定时循环。

用法（cmd，项目根目录）：
  conda activate ks
  # 单轮
  python scripts/infer/run_violation_anomaly.py --source D:/data/demo.mp4 --output outputs/pipeline_6_7.mp4 --save-frames
  # 摄像头每 300 秒巡检一轮
  python scripts/infer/run_violation_anomaly.py --source 0 --interval-seconds 300 --save-frames
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from src.anomaly.event import AnomalyEvent  # noqa: E402
from src.anomaly.heuristics import AnomalyHeuristics  # noqa: E402
from src.anomaly.motion import MotionBurstDetector  # noqa: E402
from src.common.config import Config, load_yaml  # noqa: E402
from src.common.logging import get_logger  # noqa: E402
from src.violation.detector import Detector  # noqa: E402
from src.violation.engine import _is_light_like  # noqa: E402
from src.violation.rules import RuleEngine  # noqa: E402
from src.violation.tracker import IoUTracker  # noqa: E402


def _in_roi(box, roi) -> bool:
    if not roi or list(roi) == [0, 0, 0, 0]:
        return True
    x1, y1, x2, y2 = (float(v) for v in roi)
    cx = (box[0] + box[2]) / 2.0
    cy = (box[1] + box[3]) / 2.0
    return x1 <= cx <= x2 and y1 <= cy <= y2


def _imwrite(path: str, img: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix or ".jpg", img)
    if ok:
        buf.tofile(str(p))


def run_once(vcfg, acfg, vehicle_detector, light_detector, tracker, rules, heuristics, args, log):
    """跑一轮：打开视频源 -> 逐帧检测/跟踪/双规则 -> 保存视频与事件。"""
    source = args.source or vcfg.get("video", {}).get("source", "")
    if source == "":
        raise ValueError("请指定 --source 或 config/violation.yaml 的 video.source")

    # 每轮重置状态
    tracker.tracks = []
    rules.reset()
    heuristics.reset()
    last_light: dict[str, str] = {}
    burst_det = MotionBurstDetector()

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
            ts = frame_idx / fps

            dets = vehicle_detector.detect(frame, classes=sorted(vcfg["detection"]["vehicle_classes"]))
            veh_dets = [x for x in dets if x.cls in vcfg["detection"]["vehicle_classes"]]
            tracks = tracker.update(veh_dets)

            light_by_approach: dict[str, list] = {}
            if light_detector is not None:
                d_cfg = vcfg["detection"]
                frame_area = frame.shape[0] * frame.shape[1]
                all_light = [x for x in light_detector.detect(
                    frame, conf=d_cfg.get("light_conf", 0.25))
                    if x.name in vcfg["detection"]["light_classes"]
                    and _is_light_like(x.box, frame_area,
                                       float(d_cfg.get("light_max_area_ratio", 0.02)),
                                       float(d_cfg.get("light_min_aspect", 0.3)),
                                       float(d_cfg.get("light_max_aspect", 4.0)),
                                       frame.shape[0],
                                       float(d_cfg.get("light_max_center_y_ratio", 0.6)))]
                approaches = list(vcfg.get("red_light", {}).get("approaches", []) or [])
                if approaches:
                    for appr in approaches:
                        roi = appr.get("light_roi", [0, 0, 0, 0])
                        filtered = [x for x in all_light if _in_roi(x.box, roi)]
                        light_by_approach[appr.get("id")] = [(x.name, x.conf, x.box) for x in filtered]
                else:
                    light_by_approach["auto"] = [(x.name, x.conf, x.box) for x in all_light]

            v_events = rules.update(frame_idx, ts, tracks, light_by_approach, frame=frame)
            a_events = heuristics.update(frame_idx, ts, tracks)
            for e in v_events:
                all_events.append({"source": "violation", **e.to_dict()})
            for e in a_events:
                all_events.append({"source": "anomaly", **e.to_dict()})
            frame_events = [("violation", e) for e in v_events] + [("anomaly", e) for e in a_events]

            # 画面运动突增：碰撞/翻车瞬间（检测无关，低画质也有效）
            bval = burst_det.update(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            if bval is not None:
                be = AnomalyEvent(type="impact_burst", frame_idx=frame_idx, timestamp=ts,
                                  confidence=1.0, meta={"diff": round(bval, 2)})
                all_events.append({"source": "anomaly", **be.to_dict()})
                frame_events.append(("anomaly", be))

            # 步骤2 信号灯状态（变化时记录，source=signal）
            red_class = vcfg.get("traffic_light", {}).get("red_class", "red")
            red_active = False
            if light_by_approach:
                states_now = {}
                for appr_id, dets in light_by_approach.items():
                    if dets:
                        states_now[appr_id] = sorted(dets, key=lambda x: x[1], reverse=True)[0][0]
                for appr_id, st in states_now.items():
                    if last_light.get(appr_id) != st:
                        last_light[appr_id] = st
                        all_events.append({
                            "source": "signal", "type": "light_state",
                            "frame_idx": frame_idx, "timestamp": ts,
                            "track_id": None, "bbox": [], "confidence": 1.0,
                            "meta": {"approach": appr_id, "state": st},
                        })
                red_active = any(st == red_class for st in states_now.values())
            # 红灯抑制：红灯（含后效帧）期间正常停车不算急停
            heuristics.set_red_light(red_active)

            vis = frame.copy()
            acc_events = [e for src, e in frame_events if e.type == "accident"]
            burst_events = [e for src, e in frame_events if e.type == "impact_burst"]
            acc_involved: set[int] = set()
            for e in acc_events:
                for tid in (e.meta.get("involved") or []):
                    acc_involved.add(int(tid))
            for tr in tracks:
                box = tr.last_box
                if box is None:
                    continue
                x1, y1, x2, y2 = (int(v) for v in box)
                if tr.id in acc_involved:
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
                else:
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            if acc_events:
                cv2.putText(vis, "ACCIDENT!", (30, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 4)
            if burst_events:
                cv2.putText(vis, "IMPACT!", (30, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 165, 255), 3)
            for src, e in frame_events:
                if len(e.bbox) == 4:
                    x1, y1, x2, y2 = (int(v) for v in e.bbox)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(vis, f"{src}-{e.type}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            if writer is None:
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(vis)

            if args.save_frames and frame_events:
                types = "_".join(sorted({f"{src}-{e.type}" for src, e in frame_events}))
                _imwrite(str(Path(args.frames_out) / f"frame_{frame_idx:06d}_{types}.jpg"), vis)

            frame_idx += 1
            if args.max_frames and frame_idx >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if args.events_out:
        Path(args.events_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.events_out).write_text(
            json.dumps(all_events, ensure_ascii=False, indent=2), encoding="utf-8")

    cnt = Counter((e["source"], e["type"]) for e in all_events)
    log.info("本轮处理 %d 帧，共检出 %d 起事件：%s", frame_idx, len(all_events), dict(cnt))
    return frame_idx, all_events


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--violation-config", default="config/violation.yaml")
    ap.add_argument("--anomaly-config", default="config/anomaly.yaml")
    ap.add_argument("--source", default=None, help="视频路径或摄像头索引")
    ap.add_argument("--output", default="outputs/pipeline_6_7.mp4")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--save-frames", action="store_true", help="把检出违章/异常的帧存成图片")
    ap.add_argument("--frames-out", default="D:/data/frames_pipeline")
    ap.add_argument("--events-out", default="outputs/events_6_7.json")
    ap.add_argument("--interval-seconds", type=float, default=None, help="定时巡检间隔（秒），留空只跑一轮")
    args = ap.parse_args()

    vcfg = Config(load_yaml(args.violation_config))
    acfg = Config(load_yaml(args.anomaly_config))
    log = get_logger("pipeline6_7", "INFO")

    m = vcfg["models"]
    d = vcfg["detection"]
    vehicle_detector = Detector(m["vehicle"], device=m.get("device", ""),
                                conf=d.get("vehicle_conf", 0.25), iou=d.get("iou", 0.45))
    light_w = m.get("traffic_light", "")
    light_detector = (Detector(light_w, device=m.get("device", ""),
                               conf=d.get("light_conf", 0.25), iou=d.get("iou", 0.45))
                      if light_w else None)
    t = vcfg["tracking"]
    tracker = IoUTracker(iou_threshold=float(t.get("iou_threshold", 0.3)),
                         max_age=int(t.get("max_age", 30)),
                         min_hits=int(t.get("min_hits", 3)))
    rules = RuleEngine(vcfg)
    heuristics = AnomalyHeuristics(acfg)

    while True:
        run_once(vcfg, acfg, vehicle_detector, light_detector, tracker, rules, heuristics, args, log)
        if not args.interval_seconds:
            break
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
