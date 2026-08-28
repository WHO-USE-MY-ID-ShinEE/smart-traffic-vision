"""从 ACCIDENT 真实集抽帧，构建「域匹配」的分类训练集，并可合并 cctv_accident。

标签规则（按 metadata-real.csv 的 accident_frame）：
- 负例 Non Accident：事故发生前（不含临近帧）均匀抽帧
- 正例 Accident：事故发生后（aftermath）均匀抽帧

输出目录结构（ImageFolder，可直接喂给 YOLOv8-cls）：
  <out>/{train,val}/{Accident,Non Accident}/*.jpg

用法（cmd）：
  python scripts/data_prep/extract_accident_frames.py \
      --root D:/data/ac --meta D:/data/ac/metadata-real.csv \
      --out D:/data/accident/combined --merge-cctv D:/data/accident/cctv_accident/data
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def _imwrite(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img)
    if ok:
        buf.tofile(str(path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/data/ac", help="ACCIDENT 解压根目录（含 real_videos/）")
    ap.add_argument("--meta", default="D:/data/ac/metadata-real.csv")
    ap.add_argument("--out", default="D:/data/accident/combined")
    ap.add_argument("--per-video", type=int, default=5, help="每个视频每类抽帧数")
    ap.add_argument("--val-frac", type=float, default=0.1, help="从 train split 中留出验证集比例")
    ap.add_argument("--pre-margin", type=int, default=15, help="事故前排除的临近帧数")
    ap.add_argument("--post-margin", type=int, default=10, help="事故后开始抽帧的偏移帧数")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge-cctv", default="D:/data/accident/cctv_accident/data",
                    help="额外合并该 cctv_accident 目录（train/val + 类别子目录）")
    args = ap.parse_args()

    root = Path(args.root)
    meta = pd.read_csv(args.meta)
    meta = meta[meta["split_in_distribution"] == "train"].reset_index(drop=True)
    print(f"train split 视频数: {len(meta)}")

    rng = random.Random(args.seed)
    idx = list(range(len(meta)))
    rng.shuffle(idx)
    n_val = max(1, int(len(meta) * args.val_frac))
    val_videos = {meta.iloc[i]["path"] for i in idx[:n_val]}
    print(f"验证视频数: {len(val_videos)}")

    out = Path(args.out)
    counts = {"train": {"Accident": 0, "Non Accident": 0},
              "val": {"Accident": 0, "Non Accident": 0}}

    for row in meta.itertuples(index=False):
        video = root / row.path
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            print(f"  跳过无法打开: {video}")
            continue
        no_frames = int(row.no_frames)
        af = int(row.accident_frame)
        split = "val" if row.path in val_videos else "train"
        stem = Path(row.path).stem

        # 负例：事故前
        hi = max(0, af - args.pre_margin)
        neg_idx = sorted(set(int(v) for v in np.linspace(0, hi, args.per_video)))
        # 正例：事故后
        lo = min(no_frames - 1, af + args.post_margin)
        pos_idx = sorted(set(int(v) for v in np.linspace(lo, no_frames - 1, args.per_video)))

        for label, idcs in (("Non Accident", neg_idx), ("Accident", pos_idx)):
            for fi in idcs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, frame = cap.read()
                if not ok:
                    continue
                _imwrite(out / split / label / f"{stem}_{fi:05d}.jpg", frame)
                counts[split][label] += 1
        cap.release()

    # 合并 cctv_accident
    if args.merge_cctv:
        src = Path(args.merge_cctv)
        for split in ("train", "val"):
            for label in ("Accident", "Non Accident"):
                d = src / split / label
                if not d.exists():
                    continue
                for p in sorted(d.iterdir()):
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
                        if img is not None:
                            _imwrite(out / split / label / f"cctv_{p.stem}.jpg", img)
                            counts[split][label] += 1
        print(f"已合并 cctv_accident: {src}")

    print("\n抽帧完成：")
    for split, d in counts.items():
        n_total = sum(d.values())
        print(f"  {split}: Accident={d['Accident']}  Non Accident={d['Non Accident']}  合计={n_total}")
    print(f"输出目录: {out}")


if __name__ == "__main__":
    main()
