"""车牌检测训练（YOLOv8，1 类 plate）。

用法:
    python scripts/train/train_lpr_detection.py [--epochs 80] [--batch 32] [--imgsz 640]
产物: runs/lpr/detect/weights/best.pt；训练后自动在 test 集上评估 mAP50。
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# ultralytics 配置目录放到项目内，避免写系统目录（HANDOFF 踩坑记录）
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
# MPS 上部分算子（如 CTC 等）回退 CPU，避免训练中断
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(ROOT))

import yaml
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/lpr/yolo/dataset.yaml")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--project", default="runs/lpr")
    ap.add_argument("--name", default="detect")
    args = ap.parse_args()

    data = str((ROOT / args.data).resolve())
    project = str((ROOT / args.project).resolve())  # 绝对路径，避免 ultralytics 追加到 runs 目录下
    with open(data, "r", encoding="utf-8") as f:
        ds = yaml.safe_load(f)
    print(f"[lpr-det] 训练集: {ds['train']} / 验证集: {ds['val']} / 测试集: {ds['test']}")

    model = YOLO(args.weights)
    model.train(
        data=data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=project,
        name=args.name,
        patience=15,
        seed=42,
        amp=False,
        deterministic=False,
    )

    best = str(Path(project) / args.name / "weights" / "best.pt")
    print(f"\n[lpr-det] 训练完成，测试集评估（{best}）...")
    m = YOLO(best)
    results = m.val(data=data, split="test", imgsz=args.imgsz, device=args.device)
    print(f"[lpr-det] test mAP50 = {results.box.map50:.4f}, mAP50-95 = {results.box.map:.4f}")
    print(f"[lpr-det] 权重: {best}")


if __name__ == "__main__":
    main()
