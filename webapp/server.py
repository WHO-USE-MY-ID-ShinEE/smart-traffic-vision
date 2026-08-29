"""智慧交通系统网页界面后端 v2：多摄像头(多视频)检测/跟踪/估速/LPR/违章/异常 + 跨摄检索 + 流量预测。

主界面: 4 路本地视频模拟多摄像头(循环)。
副界面: 1 路可拖拽上传视频(不循环)，结束展示汇总统计+违规/异常截图。
跑法:  python webapp/server.py  (http://127.0.0.1:8000)
"""
from __future__ import annotations

import math
import sys
import threading
import time
import uuid
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from PIL import Image
from torchvision import transforms
from werkzeug.utils import secure_filename

from src.anomaly.event import AnomalyEvent
from src.anomaly.heuristics import AnomalyHeuristics
from src.anomaly.motion import MotionBurstDetector
from src.anomaly.temporal import flow_feats, load_temporal_lstm
from src.common.config import Config, load_yaml
from src.common.geometry import iou
from src.lpr.ccpd import PROVINCES
from src.lpr.recognition import LPRRecognizer
from src.tracking.reid_model import load_reid_model
from src.traffic_forecast.forecast import TrafficForecaster
from src.violation.detector import Detector
from src.violation.engine import _is_light_like
from src.violation.rules import RuleEngine
from src.violation.tracker import IoUTracker

DEMO_VIDEOS = [
    "datasets/violations/accident/real_videos/-2UPLUV7JLg_00.mp4",
    "datasets/violations/accident/real_videos/-AztVDZ6cEE_00.mp4",
    "datasets/violations/accident/real_videos/rAqvr6D_CwU_00.mp4",  # 视频D：多车道高速持续流动车流
]
MAIN_CAMS = len(DEMO_VIDEOS)
SUB_CAM = 100
SPEED_KMH_FACTOR = 0.18  # 像素速度 -> km/h 的粗略透视换算(低画质/远景仅作"估速")
CROP_DIR = ROOT / "outputs/crops"
CROP_DIR.mkdir(parents=True, exist_ok=True)

VIOLATION_CN = {"red_light": "闯红灯", "wrong_way": "逆行", "illegal_parking": "违停",
                "lane_crossing": "压实线", "accident": "交通事故"}
ANOMALY_CN = {"congestion": "交通拥堵", "sudden_stop": "急停", "impact_burst": "撞击瞬间",
                "lstm_anomaly": "LSTM时序异常（疑似事故/剧烈运动）"}

ANOMALY_DIFF = {
    "heuristic": {
        "name": "规则引擎（启发式）",
        "summary": "基于车辆检测+跟踪的规则（拥堵/急停/撞击瞬时），事件级、能定位到具体车辆、可解释，实时告警更轻快。",
        "auc": "AUC≈0.61-0.68",
        "caveat": "依赖人工阈值，准确率较低，可能存在漏报/误报。",
    },
    "lstm": {
        "name": "LSTM 时序模型",
        "summary": "用逐帧运动特征（帧差/光流）滑窗送入 LSTM 输出整帧异常概率，帧级、端到端、更准。",
        "auc": "ACCIDENT test AUC≈0.82（≥0.80）",
        "caveat": "帧级判定，需预热约 30 帧；在线流式归一化与离线全片归一化略有差异；事件关联按画面最大车辆近似。",
    },
}

_REID_TF = transforms.Compose([
    transforms.Resize((256, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class CameraWorker:
    """单视频源(单摄像头)推理线程。"""

    def __init__(self, cam_id, source, vcfg, acfg, vehicle_det, light_det, lpr_det, lpr_rec,
                 reid_model=None, loop=True, lpr_blue=None, lstm=None, mode_holder=None):
        self.cam_id = cam_id
        self.source = source
        self.vcfg = vcfg
        self.acfg = acfg
        self.vehicle_det = vehicle_det
        self.light_det = light_det
        self.lpr_det = lpr_det
        self.lpr_rec = lpr_rec
        self.lpr_blue = lpr_blue
        self.reid_model = reid_model
        self.lstm_pack = lstm
        self.lstm_model = lstm[0] if lstm else None
        self.lstm_window = int(lstm[1]) if lstm else 30
        self.mode_holder = mode_holder
        self.lstm_thr = float(acfg.get("lstm", {}).get("thr", 0.5))
        self.lstm_suppress = int(acfg.get("lstm", {}).get("suppress_frames", 30))
        self._lprev = None
        self._lmu = np.zeros(4, np.float32)
        self._lsq = np.zeros(4, np.float32)
        self._lcnt = 0
        self._lbuf = deque(maxlen=max(1, self.lstm_window))
        self._llast = -10**9
        self.loop = loop
        self.tracker = IoUTracker(
            iou_threshold=float(vcfg["tracking"].get("iou_threshold", 0.3)),
            max_age=int(vcfg["tracking"].get("max_age", 30)),
            min_hits=int(vcfg["tracking"].get("min_hits", 3)))
        self.rules = RuleEngine(vcfg)
        self.heur = AnomalyHeuristics(acfg)
        self.burst = MotionBurstDetector()
        self._stop = False
        self._lock = threading.Lock()
        self._jpeg = None
        self.events = deque(maxlen=500)
        self.violations = deque(maxlen=120)
        self.anomalies = deque(maxlen=120)
        self.track_reid = {}
        self._last_plates = {}
        self.cur_vehicles = 0
        self.type_hist = {}
        self.cum_vehicle_ids = set()
        self.cum_vehicles = 0
        self.cum_type_hist = Counter()
        self.cur_flow = 0.0          # 当前车流量(辆/分钟，最近60秒新增车辆数)
        self.flow_times = deque()    # 新车辆首次进入的时间戳
        self.forecast_cache = {}     # 本路视频的短时流量预测(每路独立)
        self.frame_count = 0
        self._half = bool(torch.cuda.is_available())
        self._last_light = None
        self._last_red = False
        self.fps = 0.0
        self.state = "starting"
        self.finished = False
        self._thread = None

    def get_jpeg(self):
        with self._lock:
            return self._jpeg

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
            dets = self.lpr_det.detect(roi, half=self._half) if self.lpr_det else []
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
            # 蓝牌/通用兜底：LPRNet 结果不可信或为空时用 HyperLPR 重识别整辆车框
            if not self._plate_plausible(plate) and self.lpr_blue is not None:
                plate = self._hyper_plate(roi)
            if plate:
                plates[tr.id] = plate
        return plates

    @staticmethod
    def _plate_plausible(plate: str) -> bool:
        """是否像中国合法车牌：蓝牌7位/绿牌8位，首字符为省份汉字。"""
        if not plate:
            return False
        if len(plate) not in (7, 8):
            return False
        if plate[0] not in PROVINCES:
            return False
        return True

    def _hyper_plate(self, roi):
        if roi is None or roi.size == 0 or self.lpr_blue is None:
            return ""
        try:
            res = self.lpr_blue(roi)
            if not res:
                return ""
            best = max(res, key=lambda r: float(r[1]))
            return str(best[0])
        except Exception:
            return ""

    def _speed_kmh(self, tr, fps):
        vx, vy = tr.velocity(window=3)
        return math.hypot(vx, vy) * fps * SPEED_KMH_FACTOR

    def _anomaly_mode(self):
        """当前异常推理模式：heuristic(原推理) / lstm。线程间共享，GIL 保证 dict 读取原子。"""
        return (self.mode_holder or {"mode": "heuristic"}).get("mode", "heuristic")

    def _reset_lstm(self):
        """视频循环/切换时清空 LSTM 在线状态，避免跨片段特征错乱。"""
        self._lprev = None
        self._lmu = np.zeros(4, np.float32)
        self._lsq = np.zeros(4, np.float32)
        self._lcnt = 0
        self._lbuf.clear()

    def _lstm_events(self, frame, tracks, ts):
        """LSTM 在线时序巡检：每帧算运动特征→在线 z-score→滑窗→异常概率。"""
        if self.lstm_model is None:
            return []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._lprev is None:
            self._lprev = gray
            return []
        f = np.array(flow_feats(self._lprev, gray), dtype=np.float32)
        self._lprev = gray
        self._lcnt += 1
        self._lmu += f
        self._lsq += f * f
        mean = self._lmu / self._lcnt
        var = self._lsq / self._lcnt - mean * mean
        std = np.sqrt(np.maximum(var, 1e-5))
        self._lbuf.append((f - mean) / std)
        if len(self._lbuf) < self.lstm_window:
            return []
        seq = np.stack(list(self._lbuf), axis=0)
        dev = next(self.lstm_model.parameters()).device
        with torch.no_grad():
            x = torch.from_numpy(seq).unsqueeze(0).to(dev)
            p = float(torch.sigmoid(self.lstm_model(x)).item())
        if p < self.lstm_thr or (self.frame_count - self._llast) < self.lstm_suppress:
            return []
        self._llast = self.frame_count
        # LSTM 为帧级异常，事件关联到画面面积最大的车辆（近似"异常车辆"）
        target = None
        best_area = -1.0
        for tr in tracks:
            if tr.last_box is None:
                continue
            x1, y1, x2, y2 = tr.last_box
            area = (x2 - x1) * (y2 - y1)
            if area > best_area:
                best_area = area
                target = tr
        tid = target.id if target else None
        bbox = list(target.last_box) if target else []
        return [AnomalyEvent(type="lstm_anomaly", frame_idx=self.frame_count, timestamp=ts,
                             track_id=tid, bbox=bbox, confidence=round(p, 3),
                             meta={"score": round(p, 3)})]

    def _save_crop(self, frame, bbox, tag, extra=""):
        if not bbox or len(bbox) != 4:
            return None
        x1, y1, x2, y2 = (int(v) for v in bbox)
        H, W = frame.shape[:2]
        w, h = x2 - x1, y2 - y1
        if w < 8 or h < 8:
            return None
        # 以车辆框为中心，裁一个略大的正方形（放大截图，便于观察违规/异常小区域）
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        side = int(max(w, h) * 1.4)
        side = max(side, 96)
        side = min(side, W, H)
        nx1 = int(max(0, min(cx - side / 2, W - side)))
        ny1 = int(max(0, min(cy - side / 2, H - side)))
        nx2, ny2 = nx1 + side, ny1 + side
        crop = frame[ny1:ny2, nx1:nx2]
        name = f"{self.cam_id}_{tag}_{self.frame_count}_{extra}.jpg"
        try:
            ok, buf = cv2.imencode(".jpg", crop)
            if ok:
                (CROP_DIR / name).write_bytes(buf.tobytes())
                return f"/crops/{name}"
        except Exception:
            return None
        return None

    def _event_track(self, event, tracks):
        if event.track_id is not None:
            for tr in tracks:
                if tr.id == event.track_id:
                    return tr
            return None
        if event.bbox and len(event.bbox) == 4:
            best = None; best_iou = -1
            for tr in tracks:
                if tr.last_box is None:
                    continue
                v = iou(event.bbox, tr.last_box)
                if v > best_iou:
                    best_iou = v; best = tr
            if best_iou >= 0.1:
                return best
        return None

    def run(self):
        self.state = "running"
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.state = "error"
            self.finished = True
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        last_time = time.time()
        while not self._stop:
            ok, frame = cap.read()
            if not ok:
                if self.loop:
                    self._reset_lstm()
                    self._last_light = None
                    self._last_red = False
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            ts = self.frame_count / fps
            dcfg = self.vcfg["detection"]
            veh_dets = self.vehicle_det.detect(frame, classes=sorted(dcfg["vehicle_classes"]), half=self._half)
            veh = [d for d in veh_dets if d.cls in dcfg["vehicle_classes"]]
            tracks = self.tracker.update(veh)

            light_states = self._last_light or {}
            red_active = self._last_red
            if self.light_det is not None and self.frame_count % 3 == 0:
                area = frame.shape[0] * frame.shape[1]
                all_light = [x for x in self.light_det.detect(frame, conf=float(dcfg.get("light_conf", 0.25)), half=self._half)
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
                self._last_light = light_states
                self._last_red = red_active
                self.heur.set_red_light(red_active)

            v_events = self.rules.update(self.frame_count, ts, tracks, light_states, frame=frame)
            if self._anomaly_mode() == "lstm" and self.lstm_model is not None:
                a_events = self._lstm_events(frame, tracks, ts)
            else:
                a_events = self.heur.update(self.frame_count, ts, tracks)

            plates = {}
            if self.lpr_rec is not None and self.frame_count % 30 == 0:
                plates = self._recognize_plates(frame, tracks)
                self._last_plates = plates

            # ReID 低频采样(供跨摄检索)
            if self.reid_model is not None and self.frame_count % 40 == 0:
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

            # 统计与事件
            with self._lock:
                self.cur_vehicles = len(tracks)
                self.type_hist = dict(Counter(t.name for t in tracks))
                for tr in tracks:
                    if tr.id not in self.cum_vehicle_ids:
                        self.cum_type_hist[tr.name] += 1
                        self.cum_vehicle_ids.add(tr.id)
                        self.flow_times.append(ts)
                self.cum_vehicles = len(self.cum_vehicle_ids)
                # 剔除 60 秒之前进入的车辆，剩余数即为"辆/分钟"当前车流量
                cutoff = ts - 60.0
                while self.flow_times and self.flow_times[0] < cutoff:
                    self.flow_times.popleft()
                self.cur_flow = float(len(self.flow_times))
                # 每路独立短时流量预测: 用当前车流量(辆/分)外推 15/30/45/60 分钟
                self.forecast_cache = {"forecast": {m: round(self.cur_flow * m, 1) for m in (15, 30, 45, 60)},
                                       "freq": "per_video"}

            red_ids = set(); yellow_ids = set()
            for e in v_events:
                tr = self._event_track(e, tracks)
                tid = tr.id if tr else e.track_id
                if tid is not None:
                    red_ids.add(int(tid))
                plate = (self._last_plates or {}).get(tid, "未识别")
                crop = self._save_crop(frame, e.bbox, "violation", str(tid or 0))
                self._append_event("violation", ViolationDict(e.type, VIOLATION_CN.get(e.type, e.type),
                                                              tid, plate, crop))
            for e in a_events:
                tr = self._event_track(e, tracks)
                tid = tr.id if tr else e.track_id
                if tid is not None:
                    yellow_ids.add(int(tid))
                plate = (self._last_plates or {}).get(tid, "未识别")
                crop = self._save_crop(frame, e.bbox, "anomaly", str(tid or 0))
                self._append_event("anomaly", ViolationDict(e.type, ANOMALY_CN.get(e.type, e.type),
                                                            tid, plate, crop))

            vis = self._draw(frame, tracks, self._last_plates, fps, red_active, red_ids, yellow_ids)

            ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            if ok:
                with self._lock:
                    self._jpeg = buf.tobytes()
            now = time.time()
            self.fps = 0.8 * self.fps + 0.2 * (1.0 / max(now - last_time, 1e-3))
            last_time = now
            self.frame_count += 1
        cap.release()
        self.state = "stopped" if not self._stop else "stopped"
        self.finished = True

    def _append_event(self, source, d):
        with self._lock:
            ev = {"cam": self.cam_id, "source": source, **d}
            self.events.append(ev)
            if source == "violation":
                self.violations.append(ev)
            else:
                self.anomalies.append(ev)

    def _draw(self, frame, tracks, plates, fps, red_active, red_ids, yellow_ids):
        vis = frame.copy()
        for tr in tracks:
            box = tr.last_box
            if box is None:
                continue
            x1, y1, x2, y2 = (int(v) for v in box)
            color = (0, 0, 255) if tr.id in red_ids else ((0, 255, 255) if tr.id in yellow_ids else (0, 255, 0))
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = f"{tr.name} {self._speed_kmh(tr, fps):.0f}km/h"
            if tr.id in plates:
                label += f" {plates[tr.id]}"
            cv2.putText(vis, label, (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        for e in list(self.violations) + list(self.anomalies):
            pass
        if red_active:
            cv2.putText(vis, "RED", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        return vis

    def start(self):
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True

    def status(self):
        return {"cam": self.cam_id, "state": self.state, "fps": round(self.fps, 1),
                "frames": self.frame_count, "events": len(self.events),
                "vehicles": self.cur_vehicles, "cum": self.cum_vehicles, "cum_types": dict(self.cum_type_hist),
                "types": self.type_hist, "finished": self.finished, "source": str(self.source)}


def ViolationDict(etype, cn, tid, plate, crop):
    return {"type": etype, "cn": cn, "track_id": tid, "plate": plate, "crop_url": crop}


def build_app():
    app = Flask(__name__, template_folder="templates")
    vcfg = Config(load_yaml(ROOT / "config/violation.yaml"))
    acfg = Config(load_yaml(ROOT / "config/anomaly.yaml"))
    m = vcfg["models"]; d = vcfg["detection"]
    lpr_det = Detector("runs/lpr/detect/weights/best.pt", device=m.get("device", ""), conf=0.3, iou=0.5)
    lpr_rec = LPRRecognizer("runs/lpr/recog/best.pt", device="cpu")
    try:
        from hyperlpr3 import LicensePlateCatcher
        lpr_blue = LicensePlateCatcher()
        print("[lpr] HyperLPR 蓝牌/通用车牌后端已加载")
    except Exception as exc:
        lpr_blue = None
        print("[lpr] HyperLPR 不可用:", exc)
    try:
        reid_model = load_reid_model(ROOT / "runs/tracking/reid/veri_reid_best.pth",
                                     device="cuda" if torch.cuda.is_available() else "cpu")
        reid_model.eval()
    except Exception as exc:
        reid_model = None
        print("[reid] not loaded:", exc)
    lstm_pack = None
    try:
        _lstm_model, _lstm_window = load_temporal_lstm(
            acfg.get("lstm", {}).get("weights", "runs/anomaly/lstm_temporal.pt"), device="")
        _lstm_model.eval()
        lstm_pack = (_lstm_model, int(_lstm_window))
        print(f"[lstm] LSTM 时序异常模型已加载，window={int(_lstm_window)}")
    except Exception as exc:
        print("[lstm] not loaded:", exc)
    anomaly_mode = {"mode": "heuristic"}
    worker_lock = threading.Lock()
    workers = []
    sub_worker = {"w": None}

    def make_worker(source, cam_id, loop=True):
        vdet = Detector(m["vehicle"], device=m.get("device", ""),
                        conf=float(d.get("vehicle_conf", 0.25)), iou=float(d.get("iou", 0.45)))
        ldet = Detector(m["traffic_light"], device=m.get("device", ""),
                        conf=float(d.get("light_conf", 0.25)), iou=float(d.get("iou", 0.45))) if m.get("traffic_light") else None
        return CameraWorker(cam_id, Path(source), vcfg, acfg, vdet, ldet, lpr_det, lpr_rec,
                            reid_model, loop=loop, lpr_blue=lpr_blue,
                            lstm=lstm_pack, mode_holder=anomaly_mode)

    @app.route("/")
    def index():
        return render_template("index.html", main_cams=MAIN_CAMS)

    @app.route("/api/sources")
    def sources():
        return jsonify({"main": [w.status() for w in workers],
                        "sub": sub_worker["w"].status() if sub_worker["w"] else None}), 200

    @app.route("/api/start", methods=["POST"])
    def start():
        with worker_lock:
            if not workers:
                for i, v in enumerate(DEMO_VIDEOS):
                    workers.append(make_worker(v, i, loop=True))
                for w in workers:
                    w.start()
        return jsonify({"started": len(workers)})

    @app.route("/api/anomaly/mode", methods=["GET", "POST"])
    def anomaly_mode_route():
        if request.method == "POST":
            data = request.get_json(force=True, silent=True) or {}
            mode = str(data.get("mode", "heuristic"))
            if mode not in ("heuristic", "lstm"):
                return jsonify({"error": "mode must be heuristic or lstm"}), 400
            if mode == "lstm" and lstm_pack is None:
                return jsonify({"error": "LSTM 模型未加载，无法切换"}), 400
            anomaly_mode["mode"] = mode
            # 切换时清空所有 worker 的 LSTM 在线状态，避免跨模式特征错乱
            for w in workers + ([sub_worker["w"]] if sub_worker["w"] else []):
                if w is not None:
                    w._reset_lstm()
        return jsonify({"mode": anomaly_mode.get("mode", "heuristic"),
                        "lstm_ready": lstm_pack is not None,
                        "diff": ANOMALY_DIFF})

    @app.route("/api/stats/<int:cam>")
    def stats(cam):
        w = None
        if 0 <= cam < len(workers):
            w = workers[cam]
        elif cam == SUB_CAM and sub_worker["w"]:
            w = sub_worker["w"]
        if w is None:
            return jsonify({"error": "bad cam"}), 404
        with w._lock:
            data = {"cam": w.cam_id, "vehicles": w.cur_vehicles, "types": dict(w.type_hist),
                    "cum": w.cum_vehicles, "cum_types": dict(w.cum_type_hist), "frames": w.frame_count, "fps": round(w.fps, 1),
                    "cur_flow": round(w.cur_flow, 1),
                    "state": w.state, "finished": w.finished,
                    "violations": list(w.violations)[-50:], "anomalies": list(w.anomalies)[-50:],
                    "forecast": w.forecast_cache}
        return jsonify(data)

    @app.route("/api/upload", methods=["POST"])
    def upload():
        f = request.files.get("file")
        if f is None or f.filename == "":
            return jsonify({"error": "no file"}), 400
        name = secure_filename(f.filename)
        if not name.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            return jsonify({"error": "unsupported format"}), 400
        sub_worker["w"].stop() if sub_worker["w"] else None
        dst = ROOT / "outputs/upload" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        f.save(dst)
        w = make_worker(dst, SUB_CAM, loop=False)
        sub_worker["w"] = w
        w.start()
        return jsonify({"cam": SUB_CAM, "source": str(dst)})

    @app.route("/api/events/<int:cam>")
    def events(cam):
        w = None
        if 0 <= cam < len(workers):
            w = workers[cam]
        elif cam == SUB_CAM and sub_worker["w"]:
            w = sub_worker["w"]
        if w is None:
            return jsonify({"error": "bad cam"}), 404
        with w._lock:
            ev = list(w.events)
        return jsonify({"events": ev})

    @app.route("/api/tracks")
    def tracks():
        out = {}
        for w in workers + ([sub_worker["w"]] if sub_worker["w"] else []):
            if w is None:
                continue
            with w._lock:
                out[str(w.cam_id)] = [{"cam": w.cam_id, "track": t, "box": list(map(float, b))}
                                      for t, (_, b) in w.track_reid.items()]
        return jsonify(out)

    @app.route("/api/mtmc/<int:cam>/<int:tid>")
    def mtmc(cam, tid):
        target = None
        pool = workers + ([sub_worker["w"]] if sub_worker["w"] else [])
        for w in pool:
            if w is None or w.cam_id != cam:
                continue
            with w._lock:
                if tid in w.track_reid:
                    target = w.track_reid[tid][0]
        if target is None:
            return jsonify({"error": "track not found"}), 404
        results = []
        for w in pool:
            if w is None or w.cam_id == cam:
                continue
            with w._lock:
                items = [(t, f, b) for t, (f, b) in w.track_reid.items()]
            for t, f, b in items:
                if f.shape != target.shape:
                    continue
                results.append({"cam": w.cam_id, "track": t, "sim": round(float(target @ f), 3),
                                "box": list(map(float, b))})
        results.sort(key=lambda x: x["sim"], reverse=True)
        return jsonify({"query": {"cam": cam, "track": tid}, "matches": results[:5]})

    @app.route("/api/forecast")
    def forecast():
        return jsonify(forecast_cache)

    @app.route("/crops/<path:name>")
    def crops(name):
        return send_from_directory(CROP_DIR, name)

    @app.route("/stream/<int:cam>")
    def stream(cam):
        w = None
        if 0 <= cam < len(workers):
            w = workers[cam]
        elif cam == SUB_CAM and sub_worker["w"]:
            w = sub_worker["w"]
        if w is None:
            return "bad cam", 404

        def gen():
            while True:
                jpg = w.get_jpeg()
                if jpg is None:
                    time.sleep(0.05)
                    continue
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                time.sleep(0.02)

        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    try:
        forecast_cache = TrafficForecaster().predict()
    except Exception as exc:
        forecast_cache = {"forecast": {}, "error": str(exc)}
    return app


if __name__ == "__main__":
    app = build_app()
    app.run(host="127.0.0.1", port=8000, debug=False, threaded=True)