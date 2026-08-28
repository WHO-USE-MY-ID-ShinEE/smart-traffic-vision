#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""COCO 2017 车辆类(car/truck/bus) + Kaggle 车辆集 -> YOLO 训练格式

输出目录结构:
  datasets/vehicle_detection/yolo/
    images/train|val/<file>.jpg
    labels/train|val/<file>.txt
    dataset.yaml

用法:
  python scripts/data_prep/convert_coco_kaggle_yolo.py
"""
import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

# COCO category_id -> YOLO 类索引 (car/truck/bus)
COCO_VEHICLE = {3: 0, 8: 1, 6: 2}
YOLO_NAMES = {0: "car", 1: "truck", 2: "bus"}


def yolo_line(cls, x, y, w, h, img_w, img_h):
    """COCO xywh(像素) -> YOLO 归一化 cxcywh，越界裁剪，非法框返回 None。"""
    x1, y1 = x / img_w, y / img_h
    x2, y2 = (x + w) / img_w, (y + h) / img_h
    x1, x2 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))
    y1, y2 = max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = x2 - x1, y2 - y1
    return f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def convert_coco(ann_path, img_dir, out_images, out_labels):
    print(f"[COCO] {ann_path.name} ...")
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    img_id2info = {im["id"]: im for im in data["images"]}

    anns_by_img = defaultdict(list)
    for ann in data["annotations"]:
        cls = COCO_VEHICLE.get(ann["category_id"])
        if cls is None:
            continue
        anns_by_img[ann["image_id"]].append((cls, ann["bbox"]))

    n_img, n_box, n_skip = 0, 0, 0
    for img_id, anns in sorted(anns_by_img.items()):
        info = img_id2info[img_id]
        src = img_dir / info["file_name"]
        if not src.exists():
            n_skip += 1
            continue
        img_w, img_h = info["width"], info["height"]
        lines = []
        for cls, bbox in anns:
            line = yolo_line(cls, *bbox, img_w, img_h)
            if line is None:
                n_skip += 1
                continue
            lines.append(line)
        if not lines:
            continue
        out_images.mkdir(parents=True, exist_ok=True)
        out_labels.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out_images / info["file_name"])
        (out_labels / (info["file_name"].rsplit(".", 1)[0] + ".txt")).write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        n_img += 1
        n_box += len(lines)
    print(f"[COCO] images={n_img} boxes={n_box} skipped={n_skip}")
    return n_img, n_box


def convert_kaggle(csv_path, img_dir, out_images, out_labels):
    print(f"[Kaggle] {csv_path.name} ...")
    rows_by_img = defaultdict(list)
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows_by_img[row["image"]].append(
                (float(row["xmin"]), float(row["ymin"]), float(row["xmax"]), float(row["ymax"]))
            )
    n_img, n_box, n_skip = 0, 0, 0
    for name, boxes in sorted(rows_by_img.items()):
        src = img_dir / name
        if not src.exists():
            n_skip += 1
            continue
        with Image.open(src) as im:
            img_w, img_h = im.size
        lines = []
        for x1, y1, x2, y2 in boxes:
            line = yolo_line(0, x1, y1, x2 - x1, y2 - y1, img_w, img_h)
            if line is None:
                n_skip += 1
                continue
            lines.append(line)
        if not lines:
            continue
        out_images.mkdir(parents=True, exist_ok=True)
        out_labels.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out_images / name)
        (out_labels / (name.rsplit(".", 1)[0] + ".txt")).write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        n_img += 1
        n_box += len(lines)
    print(f"[Kaggle] images={n_img} boxes={n_box} skipped={n_skip}")
    return n_img, n_box


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=ROOT / "config/datasets.yaml")
    ap.add_argument("--out", default=ROOT / "datasets/vehicle_detection/yolo")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    vd = cfg["vehicle_detection"]
    out = Path(args.out)
    out_images = out / "images"
    out_labels = out / "labels"

    convert_coco(
        ROOT / vd["coco"]["annotations"] / "instances_train2017.json",
        ROOT / vd["coco"]["train_images"],
        out_images / "train",
        out_labels / "train",
    )
    convert_coco(
        ROOT / vd["coco"]["annotations"] / "instances_val2017.json",
        ROOT / vd["coco"]["val_images"],
        out_images / "val",
        out_labels / "val",
    )
    convert_kaggle(
        ROOT / vd["kaggle_car"]["path"] / "train_solution_bounding_boxes (1).csv",
        ROOT / vd["kaggle_car"]["train_images"],
        out_images / "train",
        out_labels / "train",
    )

    dataset_yaml = {
        "path": str(out.as_posix()),
        "train": "images/train",
        "val": "images/val",
        "names": YOLO_NAMES,
    }
    (out / "dataset.yaml").write_text(
        yaml.safe_dump(dataset_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    print(f"[OK] dataset.yaml -> {out / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
