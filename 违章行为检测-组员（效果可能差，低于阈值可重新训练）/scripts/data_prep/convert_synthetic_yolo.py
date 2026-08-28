"""把 ACCIDENT 合成集（CARLA）标注转成 YOLO 检测格式，用于训练车辆检测器。

合成标注结构：annotations/<视频名>.json/<视频名>.json（嵌套），
  base[]: {iteration, objects:[{tag, 2d_bbox:[[x1,y1],[x2,y2]]}]}
  iteration 与视频帧偏移 = min_iter（逐视频计算：frame_idx = iteration - min_iter）。

类别映射（保持与项目 COCO 类 id 兼容，nc=8）：
  tag 14 Car -> 2, tag 18 Motorcycle -> 3, tag 16 Bus -> 5, tag 15 Truck -> 7

用法（cmd）：
  python scripts/data_prep/convert_synthetic_yolo.py --max-videos 400 --stride 5 --max-per-video 30
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

TAG_TO_CLS = {14: 2, 18: 3, 16: 5, 15: 7}   # Car/Motorcycle/Bus/Truck -> COCO id
NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
         4: "airplane", 5: "bus", 6: "train", 7: "truck"}


def find_annotation(annot_root: Path, stem: str) -> Path | None:
    """在 annotations/ 下递归寻找 <stem>.json 文件（兼容嵌套目录结构）。"""
    for p in annot_root.rglob("*.json"):
        if p.is_file() and p.stem == stem:
            return p
    return None


def _imwrite(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img)
    if ok:
        buf.tofile(str(path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/data/ac")
    ap.add_argument("--out", default="D:/data/accident/synthetic_yolo")
    ap.add_argument("--stride", type=int, default=5, help="每隔 N 帧抽 1 帧")
    ap.add_argument("--max-per-video", type=int, default=30, help="每个视频最多抽帧数")
    ap.add_argument("--max-videos", type=int, default=None, help="最多处理视频数（None=全部）")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.root)
    videos = sorted((root / "synthetic_videos" / "videos").rglob("*.mp4"))
    if args.max_videos:
        videos = videos[: args.max_videos]
    print(f"待处理视频: {len(videos)}")

    rng = random.Random(args.seed)
    n_val = max(1, int(len(videos) * args.val_frac))
    val_set = set(rng.sample(range(len(videos)), n_val))
    print(f"val 视频数: {n_val}")

    out = Path(args.out)
    annot_root = root / "synthetic_videos" / "annotations"
    counts = {"train": 0, "val": 0}
    skipped = 0

    for idx, vp in enumerate(videos):
        split = "val" if idx in val_set else "train"
        stem = vp.stem
        ann = find_annotation(annot_root, stem)
        if ann is None:
            skipped += 1
            print(f"  无标注: {stem}")
            continue
        d = json.load(open(ann, encoding="utf-8"))
        base = d.get("base") or []
        if not base:
            skipped += 1
            continue
        min_iter = min(b["iteration"] for b in base)

        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            skipped += 1
            continue
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_saved = 0
        try:
            for k, b in enumerate(base):
                if k % args.stride != 0:
                    continue
                if n_saved >= args.max_per_video:
                    break
                fi = b["iteration"] - min_iter
                if fi < 0:
                    continue
                objs = [o for o in b["objects"] if o["tag"] in TAG_TO_CLS]
                if not objs:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, frame = cap.read()
                if not ok:
                    continue
                lines = []
                for o in objs:
                    x1, y1 = o["2d_bbox"][0]
                    x2, y2 = o["2d_bbox"][1]
                    x1, x2 = min(x1, x2), max(x1, x2)
                    y1, y2 = min(y1, y2), max(y1, y2)
                    w = max(0.0, x2 - x1); h = max(0.0, y2 - y1)
                    if w <= 0 or h <= 0:
                        continue
                    cx = (x1 + x2) / 2.0 / W
                    cy = (y1 + y2) / 2.0 / H
                    nw = w / W; nh = h / H
                    lines.append(f"{TAG_TO_CLS[o['tag']]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                if not lines:
                    continue
                name = f"{stem}_{fi:04d}"
                _imwrite(out / split / "images" / f"{name}.jpg", frame)
                lbl = out / split / "labels" / f"{name}.txt"
                lbl.parent.mkdir(parents=True, exist_ok=True)
                lbl.write_text("\n".join(lines), encoding="utf-8")
                n_saved += 1
                counts[split] += 1
        finally:
            cap.release()

    # dataset.yaml
    yaml_path = out / "dataset.yaml"
    yaml_path.write_text(
        f"path: {str(out).replace(chr(92), '/')}\n"
        "train: train/images\nval: val/images\n"
        f"nc: 8\nnames: {NAMES}\n", encoding="utf-8")

    print(f"完成：train={counts['train']} val={counts['val']} 跳过={skipped}")
    print(f"数据集: {out}  dataset.yaml 已生成")


if __name__ == "__main__":
    main()
