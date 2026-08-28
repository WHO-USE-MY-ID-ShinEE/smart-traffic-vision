"""短时流量预测推理封装：加载已训练模型，输出未来 15/30/45/60 分钟流量预测。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.traffic_forecast.model import TrafficLSTM


class TrafficForecaster:
    def __init__(self, model_path: str | Path = "runs/traffic_forecast/model.pt",
                 recent_path: str | Path = None):
        model_path = Path(model_path)
        ck = torch.load(model_path, map_location="cpu")
        self.mu = float(ck["mu"])
        self.sd = float(ck["sd"])
        self.window = int(ck["window"])
        self.horizon = int(ck["horizon"])
        self.freq = ck.get("freq", "15min")
        self.model = TrafficLSTM(1, hidden=64, num_layers=2, horizon=self.horizon)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.recent_path = Path(recent_path) if recent_path else model_path.parent / "recent_window.npy"

    def _recent(self) -> np.ndarray:
        arr = np.load(self.recent_path)
        if arr.shape[-1] != self.window:
            raise ValueError(f"recent window length {arr.shape[-1]} != {self.window}")
        return arr.astype(np.float32)

    def predict(self, steps_minutes=None) -> dict:
        """返回 {分钟: 预测流量}；默认 [15,30,45,60]（超出 horizon 则截断）。"""
        if steps_minutes is None:
            steps_minutes = [15, 30, 45, 60][: self.horizon]
        x = torch.from_numpy(self._recent()).unsqueeze(0).unsqueeze(-1)  # (1, window, 1)
        with torch.no_grad():
            out = self.model(x).numpy()[0]  # (horizon,)
        vals = out * self.sd + self.mu
        result = {}
        for m in steps_minutes:
            idx = round(m / 15) - 1
            if 0 <= idx < self.horizon:
                result[m] = round(float(max(vals[idx], 0.0)), 1)
        return {"freq": self.freq, "forecast": result, "window": self.window}