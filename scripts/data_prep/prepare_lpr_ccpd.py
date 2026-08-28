"""CCPD2020 -> LPR 训练数据准备。

产出（见 config/datasets.yaml 的 lpr 段）:
1. YOLO 车牌检测数据:
   - datasets/lpr/yolo/images/{train,val,test}/  (符号链接到原始图)
   - datasets/lpr/yolo/labels/{train,val,test}/  (YOLO 格式: class cx cy w h, 1 类 plate)
   - datasets/lpr/yolo/dataset.yaml
2. 车牌识别数据:
   - datasets/lpr/recognition/crops/{train,val,test}/  (灰度 48x160 车牌裁切图)
   - datasets/lpr/recognition/labels.csv (split,image,label)

默认沿用 CCPD2020 原始划分 (train 5769 / val 1001 / test 5006)；
传 --split 可重新随机划分（把全部数据合并后按比例切分）。
"""
import argparse
import csv
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.lpr.ccpd import crop_plate, label_for, parse_ccpd_name, plate_string


def load_cfg():
    with open(ROOT / "config" / "datasets.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["lpr"]


def collect_files(raw_cfg):
    """返回 {split: [(path, name), ...]}。"""
    out = {}
    for split in ("train", "val", "test"):
        d = ROOT / raw_cfg[split]
        files = sorted(d.glob("*.jpg"))
        out[split] = [(f, f.stem) for f in files]
    return out


def resplit(all_files, val_frac, test_frac, seed):
    """把全部文件随机重划分为 train/val/test。"""
    random.seed(seed)
    files = [f for split in ("train", "val", "test") for f in all_files[split]]
    random.shuffle(files)
    n = len(files)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    test = files[:n_test]
    val = files[n_test:n_test + n_val]
    train = files[n_test + n_val:]
    return {"train": train, "val": val, "test": test}


def write_yolo_labels(split_files, label_dir):
    bad = 0
    for path, name in split_files:
        parsed = parse_ccpd_name(name)
        x1, y1, x2, y2 = parsed["bbox"]
        img = cv2.imread(str(path))
        if img is None:
            bad += 1
            continue
        h, w = img.shape[:2]
        x1, y1 = max(0, min(x1, w)), max(0, min(y1, h))
        x2, y2 = max(0, min(x2, w)), max(0, min(y2, h))
        cx = (x1 + x2) / 2 / w
        cy = (y1 + y2) / 2 / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        (label_dir / (name + ".txt")).write_text(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
    return bad


def link_images(split_files, img_dir):
    for path, name in split_files:
        dst = img_dir / path.name
        if not dst.exists():
            os.symlink(path.resolve(), dst)


def write_recognition_crops(split, split_files, crops_dir, label_rows):
    for path, name in split_files:
        parsed = parse_ccpd_name(name)
        img = cv2.imread(str(path))
        if img is None:
            continue
        crop = crop_plate(img, parsed["bbox"])
        dst = crops_dir / (name + ".jpg")
        cv2.imwrite(str(dst), crop)
        label_rows.append([split, f"{split}/{name}.jpg", plate_string(parsed["char_indices"])])


def main():
    ap = argparse.ArgumentParser(description="CCPD2020 -> YOLO + 识别数据")
    ap.add_argument("--split", action="store_true", help="重新随机划分数据集（默认沿用原始划分）")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_cfg()
    all_files = collect_files(cfg["raw"])

    if args.split:
        splits = resplit(all_files, args.val_frac, args.test_frac, args.seed)
        print(f"重新划分 (val={args.val_frac}, test={args.test_frac}, seed={args.seed}): "
              + {k: len(v) for k, v in splits.items()}.__str__())
    else:
        splits = all_files
        print("沿用 CCPD2020 原始划分: " + {k: len(v) for k, v in splits.items()}.__str__())

    # 1) YOLO 检测数据
    yolo_cfg = cfg["yolo"]
    yolo_root = ROOT / yolo_cfg["root"]
    img_root = ROOT / yolo_cfg["images"]
    label_root = ROOT / yolo_cfg["labels"]
    for split, files in splits.items():
        img_dir = img_root / split
        label_dir = label_root / split
        img_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        bad = write_yolo_labels(files, label_dir)
        link_images(files, img_dir)
        print(f"  YOLO {split}: {len(files)} 图, 坏图 {bad}")

    dataset_yaml = {
        "path": str(yolo_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": {0: "plate"},
    }
    (ROOT / yolo_cfg["dataset_yaml"]).write_text(yaml.safe_dump(dataset_yaml, sort_keys=False))
    print("  dataset.yaml ->", yolo_cfg["dataset_yaml"])

    # 2) 识别数据
    rec_cfg = cfg["recognition"]
    crops_root = ROOT / rec_cfg["crops"]
    label_rows = [["split", "image", "label"]]
    for split, files in splits.items():
        crops_dir = crops_root / split
        crops_dir.mkdir(parents=True, exist_ok=True)
        write_recognition_crops(split, files, crops_dir, label_rows)
        print(f"  识别裁剪 {split}: {len(files)}")

    with open(ROOT / rec_cfg["labels_csv"], "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(label_rows)
    print("  labels.csv ->", rec_cfg["labels_csv"])
    print("数据准备完成。")


if __name__ == "__main__":
    main()
