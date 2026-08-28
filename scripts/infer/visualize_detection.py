#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用训练好的车辆检测器对图片/视频/目录推理并保存可视化结果

用法:
  python scripts/infer/visualize_detection.py --weights runs/detection/yolov8s_vehicle/best.pt --source <path>
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="图片/视频/目录路径")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default=str(ROOT / "outputs/detection_demo"))
    args = ap.parse_args()

    model = YOLO(args.weights)
    model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=640,
        save=True,
        project=str(ROOT / "outputs"),
        name="detection_demo",
    )
    print(f"[OK] 结果保存至 {ROOT / 'outputs/detection_demo'}")


if __name__ == "__main__":
    main()
