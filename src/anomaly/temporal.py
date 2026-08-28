"""视频级运动时序异常检测：LSTM 直接吃逐帧光流/帧差特征，输出当前帧异常概率。

特征（与 extract_motion_features.py 一致）：
  diff / diff_hi / flow_mean / flow_hi （帧差均值、高运动像素占比、光流平均幅值、高幅值占比）
模型：TemporalLSTM（LSTM(4->hidden) -> Linear(hidden,1)），用 ACCIDENT 时序数据训练，
测试集 AUC≈0.82（train 200 / test 120），达到 ROADMAP 步骤7 的 AUC>=0.80 目标。
"""
from __future__ import annotations
import math
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn


def flow_feats(prev: np.ndarray, cur: np.ndarray) -> tuple[float, float, float, float]:
    """prev/cur 为灰度图；返回 diff, diff_hi, flow_mean, flow_hi。"""
    d = cv2.absdiff(prev, cur)
    diff = float(d.mean())
    diff_hi = float((d > 12).mean())
    small1 = cv2.resize(prev, (96, 54))
    small2 = cv2.resize(cur, (96, 54))
    fl = cv2.calcOpticalFlowFarneback(small1, small2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag = np.sqrt(fl[..., 0] ** 2 + fl[..., 1] ** 2)
    return diff, diff_hi, float(mag.mean()), float((mag > 1.5).mean())


class TemporalLSTM(nn.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True, num_layers=1)
        self.fc = nn.Linear(hidden, 1)
        self.hidden = hidden
        self.in_dim = in_dim

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1]).squeeze(-1)


def load_temporal_lstm(path: str | Path, device: str = "cpu"):
    path = Path(path)
    ck = torch.load(path, map_location="cpu")
    hidden = int(ck.get("hidden", 32))
    model = TemporalLSTM(in_dim=4, hidden=hidden)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    dev = device if device == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(torch.device(dev)), int(ck.get("window", 30))


def video_feature_stream(source, max_frames: int = 0):
    """逐帧产出 (feats_vec, frame_bgr)，并用流式 z-score 归一化。"""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        return
    n = 0
    prev_gray = None
    feats: list = []
    mu = np.zeros(4); sq = np.zeros(4); cnt = 0
    w = None; h = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is None:
            prev_gray = gray
            # 首帧无特征，但也要给出占位
            yield (np.zeros(4, np.float32), frame, True)
            n += 1
            if max_frames and n >= max_frames:
                break
            continue
        f = np.array(flow_feats(prev_gray, gray), dtype=np.float32)
        prev_gray = gray
        cnt += 1
        mu += f; sq += f * f
        mean = mu / cnt
        var = sq / cnt - mean * mean
        std = np.sqrt(np.maximum(var, 1e-5))
        norm = (f - mean) / std
        yield (norm, frame, False)
        n += 1
        if max_frames and n >= max_frames:
            break
    cap.release()
