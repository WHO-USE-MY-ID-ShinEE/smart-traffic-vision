"""在 Kaggle 事故数据集（Accident Detection From CCTV Footage）上评估帧级异常得分 AUC。

方法：对每张帧做车辆检测，用「车辆密度 + 车辆包围盒最大重叠(碰撞代理)」合成一个
0~1 的异常得分，再对 Accident / Non Accident 标签计算 ROC-AUC。

说明：这是方案 B（启发式）的快速基线，用来验证数据集划分是否可用；若想稳定达到
ROADMAP 验收的 AUC>=0.80，建议在 `D:/data/accident/cctv_accident` 上训练方案 A
（帧级二分类，如 YOLOv8-cls / ResNet）。

用法：
  python scripts/anomaly/eval_accident_auc.py --split test --weights yolov8n.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from tqdm import tqdm

from src.common.config import Config, load_yaml  # noqa: E402
from src.common.geometry import iou  # noqa: E402
from src.violation.detector import Detector  # noqa: E402


def frame_score(boxes: list[tuple]) -> float:
    """静止单帧的异常得分：车辆密度 + 包围盒最大重叠（碰撞代理）。"""
    n = len(boxes)
    if n == 0:
        return 0.0
    density = min(1.0, n / 8.0)
    max_iou = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            max_iou = max(max_iou, iou(boxes[i], boxes[j]))
    overlap = min(1.0, max_iou * 2.0)
    return 0.5 * density + 0.5 * overlap


def load_split(root: Path, split: str) -> tuple[list[Path], list[int]]:
    paths: list[Path] = []
    labels: list[int] = []
    for label, folder in ((1, "Accident"), (0, "Non Accident")):
        d = root / "data" / split / folder
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                paths.append(p)
                labels.append(label)
    return paths, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="config/datasets.yaml")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="")
    ap.add_argument("--max", type=int, default=None, help="最多评估多少张（调试用）")
    args = ap.parse_args()

    cfg = Config(load_yaml(args.datasets))
    root = Path(cfg["datasets"]["accident"]["path"])
    print(f"数据集根目录: {root}")

    paths, labels = load_split(root, args.split)
    if args.max:
        paths, labels = paths[: args.max], labels[: args.max]
    if not paths:
        print("未找到图片，请确认 accident.path 正确且已下载 cctv_accident。")
        return

    detector = Detector(args.weights, device=args.device, conf=args.conf)
    scores: list[float] = []
    for p in tqdm(paths, desc=f"eval {args.split}"):
        img = __import__("cv2").imdecode(
            np.fromfile(str(p), dtype=np.uint8), __import__("cv2").IMREAD_COLOR)
        if img is None:
            scores.append(0.0)
            continue
        dets = detector.detect(img, classes=[2, 3, 5, 7])
        boxes = [d.box for d in dets]
        scores.append(frame_score(boxes))

    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    from sklearn.metrics import roc_auc_score, average_precision_score
    auc = roc_auc_score(y, s)
    ap_score = average_precision_score(y, s)
    print(f"[{args.split}] 样本数={len(y)} 正例={int(y.sum())} AUC={auc:.4f} AP={ap_score:.4f}")


if __name__ == "__main__":
    main()
