#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""训练 YOLO 车辆检测器 (car/truck/bus)

数据: datasets/vehicle_detection/yolo/dataset.yaml（由 convert_coco_kaggle_yolo.py 生成）
权重: 默认 yolov8s.pt（COCO 预训练，首次运行自动下载）

用法:
  python scripts/train/train_detection.py --epochs 40 --batch 8
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "datasets/vehicle_detection/yolo/dataset.yaml"))
    ap.add_argument("--weights", default="yolov8s.pt", help="预训练权重或已训练权重路径")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="yolov8s_vehicle", help="runs/detection 下的实验名")
    args = ap.parse_args()

    data = Path(args.data)
    if not data.exists():
        raise SystemExit(f"数据集配置不存在: {data}（请先运行 scripts/data_prep/convert_coco_kaggle_yolo.py）")

    model = YOLO(args.weights)
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(ROOT / "runs/detection"),
        name=args.name,
        patience=10,
        seed=0,
    )


if __name__ == "__main__":
    main()
