"""在 S2TLD 上微调 YOLO 信号灯检测器（供闯红灯规则使用）。

用法：
  python scripts/train/train_traffic_light_detector.py \
      --data datasets/traffic_light/s2tld/dataset.yaml \
      --epochs 50 --imgsz 640 --name traffic_light
"""
from __future__ import annotations

import argparse

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset.yaml 路径")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--project", default="runs/train")
    ap.add_argument("--name", default="traffic_light")
    args = ap.parse_args()

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()