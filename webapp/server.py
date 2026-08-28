"""智慧交通系统网页界面后端：多摄像头(多视频)检测/跟踪/LPR/违章/异常 + 跨摄检索 + 流量预测。

跑法:  python webapp/server.py  (默认 http://127.0.0.1:8000)
用多个本地视频代替摄像头验收。每个视频一个 worker 线程，输出 MJPEG 标注流。
"""
from __future__ import annotations

import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from flask import Flask, Response, jsonify, render_template, request
from PIL import Image
from torchvision import transforms

from src.anomaly.heuristics import AnomalyHeuristics
from src.anomaly.motion import MotionBurstDetector
from src.common.config import Config, load_yaml
from src.lpr.recognition import LPRRecognizer
from src.tracking.reid_model import load_reid_model
from src.traffic_forecast.forecast import TrafficForecaster
from src.violation.detector import Detector
from src.violation.engine import _is_light_like
from src.violation.rules import RuleEngine
from src.violation.tracker import IoUTracker

DEMO_VIDEOS = [
    "datasets/violations/accident/real_videos/-2UPLUV7JLg_00.mp4",
    "datasets/violations/accident/real_videos/-9oifpjUxxM_00.mp4",
    "datasets/violations/accident/real_videos/-AztVDZ6cEE_00.mp4",
    "datasets/violations/accident/real_videos/-gbcp_G6NAE_00.mp4",
]

_REID_TF = transforms.Compose([
    transforms.Resize((256, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class CameraWorker:
    """单个视频源(模拟单摄像头)的推理线程。"""

    def __init__(self, cam_id, source, vcfg, acfg, vehicle_det, light_det, lpr_det, lpr_rec,
                 reid_model=None, loop=True):
        self.cam_id = cam_id
        self.source = source
        self.vcfg = vcfg
        self.acfg = acfg
        self.vehicle_det = vehicle_det
        self.light_det = light_det
        self.lpr_det = lpr_det
        self.lpr_rec = lpr_rec
        self.reid_model = reid_model
        self.tracker = IoUTracker(
            iou_threshold=float(vcfg["tracking"].get("iou_threshold", 0.3)),
            max_age=int(vcfg["tracking"].get("max_age", 30)),
            min_hits=int(vcfg["tracking"].get("min_hits", 3)))
        self.rules = RuleEngine(vcfg)
        self.heur = AnomalyHeuristics(acfg)
        self.burst = MotionBurstDetector()
        self.loop = loop
        self._stop = False
        self._lock = threading.Lock()
        self._jpeg = None
        self.events = deque(maxlen=300)
        self.track_reid = {}
        self.frame_count = 0
        self.fps = 0.0
        self.state = "starting"
        self._thread = None

    def get_jpeg(self):
        with self._lock:
            return self._jpeg

    def _append_events(self, source, payload):
        with self._lock:
            self.events.append({"ts": time.time(), "cam": self.cam_id, "source": source, **payload})

    def _reid_feat(self, crop):
        if self.reid_model is None:
            return None
        try:
            img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            x = _REID_TF(img).unsqueeze(0)
            dev = next(self.reid_model.parameters()).device
            with torch.no_grad():
                feat = self.reid_model.infer(x.to(dev))
            return feat[0].cpu().numpy().astype(np.float32)
        except Exception:
            return None

    def _recognize_plates(self, frame, tracks):
        plates = {}
        for tr in tracks:
            box = tr.last_box
            if box is None:
                continue
            x1, y1, x2, y2 = (int(v) for v in box)
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue
            roi = frame[y1:y2, x1:x2]
            dets = self.lpr_det.detect(roi) if self.lpr_det else []
            best = max(dets, key=lambda d: d.conf) if dets else None
            if best is None or best.conf < 0.3:
                continue
            px1, py1, px2, py2 = (int(v) for v in best.box)
            crop = roi[py1:py2, px1:px2]
            if crop.size == 0:
                continue
            try:
                plate = self.lpr_rec.recognize(crop)
            except Exception:
                plate = ""
            if plate:
                plates[tr.id] = plate
        return plates

    def run(self):
        self.state = "running"
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.state = "error"
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        last_time = time.time()
        while not self._stop:
            ok, frame = cap.read()
            if not ok:
                if self.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            ts = self.frame_count / fps
            dcfg = self.vcfg["detection"]
            veh_dets = self.vehicle_det.detect(frame, classes=sorted(dcfg["vehicle_classes"]))
            veh = [d for d in veh_dets if d.cls in dcfg["vehicle_classes"]]
            tracks = self.tracker.update(veh)

            light_states = {}
            red_active = False
            if self.light_det is not None:
                area = frame.shape[0] * frame.shape[1]
                all_light = [x for x in self.light_det.detect(frame, conf=float(dcfg.get("light_conf", 0.25)))
                             if x.name in dcfg["light_classes"]
                             and _is_light_like(x.box, area,
                                                float(dcfg.get("light_max_area_ratio", 0.02)),
                                                float(dcfg.get("light_min_aspect", 0.3)),
                                                float(dcfg.get("light_max_aspect", 4.0)),
                                                frame.shape[0],
                                                float(dcfg.get("light_max_center_y_ratio", 0.6)))]
                light_states = {"auto": [(x.name, x.conf, x.box) for x in all_light]}
                red_class = self.vcfg["traffic_light"].get("red_class", "red")
                red_active = any(st == red_class for st, _, _ in light_states.get("auto", []))
                self.heur.set_red_light(red_active)

            v_events = self.rules.update(self.frame_count, ts, tracks, light_states, frame=frame)
            a_events = self.heur.update(self.frame_count, ts, tracks)

            plates = {}
            if self.lpr_rec is not None and self.frame_count % 12 == 0:
                plates = self._recognize_plates(frame, tracks)

            if self.reid_model is not None and self.frame_count % 20 == 0:
                with self._lock:
                    for tr in tracks:
                        box = tr.last_box
                        if box is None:
                            continue
                        x1, y1, x2, y2 = (int(v) for v in box)
                        roi = frame[y1:y2, x1:x2]
                        if roi.size == 0:
                            continue
                        f = self._reid_feat(roi)
                        if f is not None:
                            self.track_reid[tr.id] = (f, box)

            for e in v_events:
                self._append_events("violation", {"type": e.type,
                                                  "bbox": list(map(float, e.bbox)) if len(e.bbox) == 4 else []})
            for e in a_events:
                self._append_events("anomaly", {"type": e.type,
                                                "bbox": list(map(float, e.bbox)) if len(e.bbox) == 4 else []})
            for tid, plate in plates.items():
                self._append_events("lpr", {"type": "plate", "plate": plate, "track_id": tid})

            vis = self._draw(frame, tracks, plates, red_active, v_events, a_events)
            ok, buf = cv2.imencode(".jpg", vis)
            if ok:
                with self._lock:
                    self._jpeg = buf.tobytes()
            now = time.time()
            self.fps = 0.8 * self.fps + 0.2 * (1.0 / max(now - last_time, 1e-3))
            last_time = now
            self.frame_count += 1
        cap.release()
        self.state = "stopped"

    def _draw(self, frame, tracks, plates, red_active, v_events, a_events):
        vis = frame.copy()
        for tr in tracks:
            box = tr.last_box
            if box is None:
                continue
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"ID {tr.id}"
            if tr.id in plates:
                label += f" {plates[tr.id]}"
            cv2.putText(vis, label, (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        for e in v_events + a_events:
            if len(e.bbox) == 4:
                x1, y1, x2, y2 = (int(v) for v in e.bbox)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(vis, e.type.upper(), (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        if red_active:
            cv2.putText(vis, "RED", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        return vis

    def start(self):
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True

    def status(self):
        return {"cam": self.cam_id, "state": self.state, "fps": round(self.fps, 1),
                "frames": self.frame_count, "events": len(self.events), "source": self.source}


def build_app():
    app = Flask(__name__, template_folder="templates")
    vcfg = Config(load_yaml(ROOT / "config/violation.yaml"))
    acfg = Config(load_yaml(ROOT / "config/anomaly.yaml"))
    m = vcfg["models"]; d = vcfg["detection"]
    lpr_det = Detector("runs/lpr/detect/weights/best.pt", device=m.get("device", ""), conf=0.3, iou=0.5)
    lpr_rec = LPRRecognizer("runs/lpr/recog/best.pt", device="cpu")
    try:
        reid_model = load_reid_model(ROOT / "runs/tracking/reid/veri_reid_best.pth",
                                     device="cuda" if torch.cuda.is_available() else "cpu")
        reid_model.eval()
        print("[reid] loaded veri_reid_best.pth")
    except Exception as exc:
        reid_model = None
        print("[reid] not loaded:", exc)
    worker_lock = threading.Lock()
    workers = []

    def make_worker(source, cam_id):
        vdet = Detector(m["vehicle"], device=m.get("device", ""),
                        conf=float(d.get("vehicle_conf", 0.25)), iou=float(d.get("iou", 0.45)))
        ldet = Detector(m["traffic_light"], device=m.get("device", ""),
                        conf=float(d.get("light_conf", 0.25)), iou=float(d.get("iou", 0.45))) if m.get("traffic_light") else None
        return CameraWorker(cam_id, source, vcfg, acfg, vdet, ldet, lpr_det, lpr_rec, reid_model)

    @app.route("/")
    def index():
        return render_template("index.html", cam_count=len(DEMO_VIDEOS))

    @app.route("/api/sources")
    def sources():
        return jsonify({"videos": [w.status() for w in workers]}), 200

    @app.route("/api/start", methods=["POST"])
    def start():
        with worker_lock:
            if not workers:
                for i, v in enumerate(DEMO_VIDEOS):
                    workers.append(make_worker(v, i))
                for w in workers:
                    w.start()
        return jsonify({"started": len(workers)})

    @app.route("/api/events/<int:cam>")
    def events(cam):
        if cam < 0 or cam >= len(workers):
            return jsonify({"error": "bad cam"}), 404
        with workers[cam]._lock:
            ev = list(workers[cam].events)
        return jsonify({"events": ev})

    @app.route("/api/tracks")
    def tracks():
        out = {}
        for w in workers:
            with w._lock:
                out[str(w.cam_id)] = [{"cam": w.cam_id, "track": t, "box": list(map(float, b))}
                                      for t, (_, b) in w.track_reid.items()]
        return jsonify(out)

    @app.route("/api/mtmc/<int:cam>/<int:tid>")
    def mtmc(cam, tid):
        if cam < 0 or cam >= len(workers):
            return jsonify({"error": "bad cam"}), 404
        target = None
        with workers[cam]._lock:
            if tid in workers[cam].track_reid:
                target = workers[cam].track_reid[tid][0]
        if target is None:
            return jsonify({"error": "track not found"}), 404
        results = []
        for w in workers:
            if w.cam_id == cam:
                continue
            with w._lock:
                items = [(t, f, b) for t, (f, b) in w.track_reid.items()]
            for t, f, b in items:
                if f.shape != target.shape:
                    continue
                sim = float(np.dot(target, f))
                results.append({"cam": w.cam_id, "track": t, "sim": round(sim, 3),
                                "box": list(map(float, b))})
        results.sort(key=lambda x: x["sim"], reverse=True)
        return jsonify({"query": {"cam": cam, "track": tid}, "matches": results[:5]})

    @app.route("/api/forecast")
    def forecast():
        try:
            return jsonify(TrafficForecaster().predict())
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.route("/stream/<int:cam>")
    def stream(cam):
        if cam < 0 or cam >= len(workers):
            return "bad cam", 404

        def gen():
            while True:
                jpg = workers[cam].get_jpeg()
                if jpg is None:
                    time.sleep(0.05)
                    continue
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                time.sleep(0.02)

        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


if __name__ == "__main__":
    app = build_app()
    app.run(host="127.0.0.1", port=8000, debug=False, threaded=True)