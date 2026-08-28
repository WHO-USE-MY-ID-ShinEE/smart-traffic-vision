"""方案 A：帧级事故二分类训练（YOLOv8-cls）。

数据：Kaggle 事故集 Accident Detection From CCTV Footage（cctv_accident），
目录结构即 ImageFolder 格式：
  <data>/train/{Accident,Non Accident}
  <data>/val/{Accident,Non Accident}
  <data>/test/{Accident,Non Accident}

用法（cmd，项目根目录）：
  conda activate ks
  python scripts/train/train_accident_classifier.py --epochs 20 --imgsz 320 --batch 16 --name accident_cls
训练产物：runs/accident_cls/train/weights/best.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import load_yaml  # noqa: E402

# 预训练权重镜像（GitHub 下载失败时自动尝试）
_MIRRORS = (
    "https://hf-mirror.com/Ultralytics/YOLOv8/resolve/main/{name}",
    "https://huggingface.co/Ultralytics/YOLOv8/resolve/main/{name}",
)


def ensure_model(model: str) -> str:
    """若预训练 .pt 本地不存在，先尝试从镜像下载；失败则交由 ultralytics 走官方源。"""
    if not model.endswith(".pt") or Path(model).exists():
        return model
    out = Path("models") / model
    import urllib.request

    for url in _MIRRORS:
        try:
            print(f"尝试从镜像下载 {model} ...")
            urllib.request.urlretrieve(url.format(name=model), out)
            if out.stat().st_size > 1_000_000:
                print(f"下载成功: {out}")
                return str(out)
        except Exception as e:  # noqa: BLE001
            print(f"镜像下载失败（{type(e).__name__}），尝试下一个源 ...")
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="config/datasets.yaml")
    ap.add_argument("--data", default=None, help="分类数据根目录（默认取 datasets.yaml 的 accident.path/data）")
    ap.add_argument("--model", default="yolov8n-cls.pt",
                    help="预训练分类模型（默认 yolov8n-cls.pt；也可用 yolov8n-cls.yaml 从零训练）")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="accident_cls")
    ap.add_argument("--device", default="", help="留空自动选择（有 CUDA 用 cuda）")
    args = ap.parse_args()

    if args.data is None:
        dcfg = load_yaml(args.datasets)
        args.data = str(Path(dcfg["datasets"]["accident"]["path"]) / "data")
    data = Path(args.data)

    for sub in ("train", "val"):
        if not (data / sub).exists():
            print(f"[错误] 缺少 {data / sub}，请确认 cctv_accident 已下载且目录为 train/val/test + 类别子目录")
            return
    classes = sorted(p.name for p in (data / "train").iterdir() if p.is_dir())
    print(f"数据目录: {data}  类别: {classes}")
    train_n = sum(1 for _ in (data / "train").rglob("*.*"))
    val_n = sum(1 for _ in (data / "val").rglob("*.*"))
    print(f"train={train_n} val={val_n}（类别目录: Accident / Non Accident）")

    model_path = ensure_model(args.model)
    print(f"使用模型: {model_path}")

    from ultralytics import YOLO
    model = YOLO(model_path)
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        project="runs/accident_cls",
        name=args.name,
    )

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    print(f"\n训练完成，最佳权重: {best}")
    print(f"评估 ACCIDENT 真实集时序定位 AUC：")
    print(f"  python scripts/anomaly/eval_accident_real_auc.py --split test --weights {best}")


if __name__ == "__main__":
    main()
