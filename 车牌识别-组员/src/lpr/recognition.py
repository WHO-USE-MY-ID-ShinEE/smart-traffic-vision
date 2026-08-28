"""LPRNet 识别推理封装（单图/批量）。"""
import os

import cv2
import numpy as np
import torch

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from src.lpr.ccpd import IMG_H, IMG_W, N_CLASSES, decode_sequence
from src.lpr.model import LPRNet, greedy_decode


class LPRRecognizer:
    def __init__(self, weights: str, device: str = "auto"):
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = LPRNet(num_classes=N_CLASSES)
        ckpt = torch.load(weights, map_location="cpu")
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()

    def _preprocess(self, img_bgr: np.ndarray) -> torch.Tensor:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (IMG_W, IMG_H), interpolation=cv2.INTER_CUBIC)
        x = torch.from_numpy(gray).float().div_(255.0).unsqueeze(0).unsqueeze(0)
        return x

    def recognize(self, img_bgr: np.ndarray) -> str:
        """识别一张车牌裁剪图（BGR），返回车牌字符串。"""
        x = self._preprocess(img_bgr)
        with torch.no_grad():
            logits = self.model(x.to(self.device))
        return decode_sequence(greedy_decode(logits)[0])

    def recognize_batch(self, imgs_bgr) -> list:
        xs = torch.cat([self._preprocess(im) for im in imgs_bgr], dim=0)
        with torch.no_grad():
            logits = self.model(xs.to(self.device))
        return [decode_sequence(s) for s in greedy_decode(logits)]
