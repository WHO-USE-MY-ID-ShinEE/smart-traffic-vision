"""抽取 ACCIDENT 视频的逐帧运动特征（检测无关），供时序分类器训练/评估。

特征（每帧，stride 可调）：
  diff / diff_hi  帧间绝对差均值、高运动像素占比
  flow_mean/flow_hi  低分辨率 Farneback 光流幅值均值、高运动占比

输出：每视频一个 npz 到 <out>/<split>/<视频名>.npz，含 feats/frames/accident_frame/no_frames。

用法（cmd）：
  python scripts/anomaly/extract_motion_features.py --split train
  python scripts/anomaly/extract_motion_features.py --split test --max-videos 200
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.common.config import Config, load_yaml  # noqa: E402


def flow_feats(prev: np.ndarray, cur: np.ndarray) -> tuple[float, float, float, float]:
    """prev/cur 为灰度图；返回 diff, diff_hi, flow_mean, flow_hi。"""
    d = cv2.absdiff(prev, cur)
    diff = float(d.mean())
    diff_hi = float((d > 12).mean())
    small1 = cv2.resize(prev, (96, 54))
    small2 = cv2.resize(cur, (96, 54))
    fl = cv2.calcOpticalFlowFarneback(small1, small2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag = np.sqrt(fl[..., 0] ** 2 + fl[..., 1] ** 2)
    return diff, diff_hi, float(mag.mean()), float((mag > 1.5).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="config/datasets.yaml")
    ap.add_argument("--meta", default=None)
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--out", default="D:/data/accident/motion_feats")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max-videos", type=int, default=None)
    args = ap.parse_args()

    dcfg = Config(load_yaml(args.datasets))
    root = Path(dcfg["datasets"]["accident_bench"]["path"])
    meta_path = Path(args.meta) if args.meta else root / "metadata-real.csv"
    meta = pd.read_csv(meta_path)
    meta = meta[meta["split_in_distribution"] == args.split].reset_index(drop=True)
    if args.max_videos:
        meta = meta.head(args.max_videos)

    out_dir = Path(args.out) / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"处理 {len(meta)} 个 {args.split} 视频 -> {out_dir}")

    for row in tqdm(meta.itertuples(index=False), total=len(meta), desc=f"extract {args.split}"):
        video = root / row.path
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            print(f"  跳过无法打开: {video}")
            continue
        ok, prev = cap.read()
        if not ok:
            cap.release()
            continue
        prev_g = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
        feats: list[tuple] = []
        frames: list[int] = []
        i = 1
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if i % args.stride == 0:
                    cur_g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    feats.append(flow_feats(prev_g, cur_g))
                    frames.append(i)
                    prev_g = cur_g
                i += 1
        finally:
            cap.release()
        if feats:
            np.savez(
                out_dir / f"{Path(row.path).stem}.npz",
                feats=np.asarray(feats, dtype=np.float32),
                frames=np.asarray(frames, dtype=np.int32),
                accident_frame=int(row.accident_frame),
                no_frames=int(row.no_frames),
            )
    print("完成")


if __name__ == "__main__":
    main()
