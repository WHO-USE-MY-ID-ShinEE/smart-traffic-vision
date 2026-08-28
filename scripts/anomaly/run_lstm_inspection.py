"""用 LSTM 运动时序模型对单个视频做异常巡检：输出逐帧异常概率并可视化。

用法：
  python scripts/anomaly/run_lstm_inspection.py --source <视频> --max-frames 600
  产物: outputs/lstm_inspection.mp4 + outputs/lstm_inspection.json
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
import torch
from src.anomaly.temporal import TemporalLSTM, flow_feats, load_temporal_lstm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--weights", default="runs/anomaly/lstm_temporal.pt")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--max-frames", type=int, default=0, help="0=全部")
    ap.add_argument("--out-video", default="outputs/lstm_inspection.mp4")
    ap.add_argument("--out-json", default="outputs/lstm_inspection.json")
    args = ap.parse_args()

    model, ck_window = load_temporal_lstm(args.weights, device="")
    window = int(args.window or ck_window)
    dev = next(model.parameters()).device

    # 第一遍：收集全部原始特征，计算全视频 z-score
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print("[错误] 无法打开", args.source); return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    raw = []
    prev = None
    while True:
        ok, frame = cap.read()
        if not ok: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            raw.append(flow_feats(prev, gray))
        prev = gray
        if args.max_frames and len(raw) >= args.max_frames:
            break
    cap.release()
    if not raw:
        print("[错误] 无帧"); return
    F = np.asarray(raw, dtype=np.float32)
    mu = F.mean(0); sd = F.std(0) + 1e-5
    Fn = (F - mu) / sd

    # 第二遍：重读视频，滑动窗口 -> LSTM 概率
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened(): return
    writer = None
    events = []
    prev = None
    framet = 0; feat_i = 0
    scores = []
    while True:
        ok, frame = cap.read()
        if not ok: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        feat_vec = None
        if prev is not None and feat_i < len(Fn):
            feat_vec = Fn[feat_i]
        # 窗口：前 window-1 帧用 0 填充，直到有足够特征
        if feat_vec is None:
            seq = np.zeros((window, 4), np.float32)
            scores.append(0.0)
        else:
            lo = max(0, feat_i - window + 1)
            seq = Fn[lo:feat_i + 1]
            if len(seq) < window:
                seq = np.vstack([np.zeros((window - len(seq), 4), np.float32), seq])
            x = torch_tensor(seq, dev)
            with torch.no_grad():
                p = torch.sigmoid(model(x)).item()
            scores.append(float(p))
            if p >= args.thr:
                events.append({"frame": framet, "time": round(framet / fps, 2), "score": round(p, 3)})
                cv2.rectangle(frame, (10, 10), (frame.shape[1] - 10, frame.shape[0] - 10), (0, 0, 255), 3)
                cv2.putText(frame, f"ANOMALY {p:.2f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        if writer is None:
            h, w = frame.shape[:2]
            Path(args.out_video).parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(args.out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(frame)
        framet += 1; feat_i += 1
        prev = gray
        if args.max_frames and framet >= args.max_frames:
            break
    cap.release()
    if writer is not None:
        writer.release()

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"fps": fps, "events": events,
                                               "max_score": round(max(scores) if scores else 0, 3)},
                                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"处理 {framet} 帧，异常帧 {len(events)}，max_score={max(scores) if scores else 0:.3f}")
    print("可视化:", args.out_video, "事件:", args.out_json)


def torch_tensor(seq, dev):
    import torch
    return torch.from_numpy(seq).unsqueeze(0).to(dev)


if __name__ == "__main__":
    main()
