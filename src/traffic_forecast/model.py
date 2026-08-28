"""短时流量预测模型：LSTM 序列到序列(多步) + 历史均值基线。"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def make_windows(series: np.ndarray, window: int, horizon: int, stride: int = 1):
    """把一维序列切成 (X: (N, window), y: (N, horizon)) 窗口，返回两个 numpy 数组。"""
    xs, ys = [], []
    for i in range(0, len(series) - window - horizon + 1, stride):
        xs.append(series[i: i + window])
        ys.append(series[i + window: i + window + horizon])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def baseline_forecast(x: np.ndarray, horizon: int = 4):
    """历史均值基线：用输入窗口均值作为未来 horizon 步预测。输入 (N, window) -> (N, horizon)。"""
    mean = x.mean(axis=1, keepdims=True)
    return np.repeat(mean, horizon, axis=1)


class TrafficLSTM(nn.Module):
    def __init__(self, input_dim: int = 1, hidden: int = 64, num_layers: int = 2, horizon: int = 4):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x):  # x: (B, window, 1)
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)