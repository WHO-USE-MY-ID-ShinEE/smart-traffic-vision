"""视频级时序分类器：用逐帧运动特征的滑动窗口，判断当前帧是否处于事故后。

输入：extract_motion_features.py 抽取的 <feats_root>/<split>/<视频名>.npz
特征（对每帧构造窗口）：
  raw4 + 当前均值(cur) + 历史基线(base) + 运动骤降(drop = (base-cur)/(base+eps))
标签：frames >= accident_frame 为正例（事故后）。

用法（cmd）：
  python scripts/anomaly/extract_motion_features.py --split train
  python scripts/anomaly/extract_motion_features.py --split test --max-videos 200
  python scripts/anomaly/train_temporal_model.py --max-test-videos 200
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from src.common.config import Config, load_yaml  # noqa: E402


def windowed(feats: np.ndarray, j: int, w: int) -> list[float]:
    raw = feats[j]
    lo = max(0, j - w)
    cur = feats[max(0, j - 1): j + 2].mean(axis=0)
    if j - lo >= 2:
        base = feats[lo:j - 1].mean(axis=0)
    else:
        base = raw
    eps = 1e-4
    drop_hi = (base[1] - cur[1]) / (base[1] + eps)
    drop_fhi = (base[3] - cur[3]) / (base[3] + eps)
    return [raw[0], raw[1], raw[2], raw[3],
            cur[1], cur[3], base[1], base[3], drop_hi, drop_fhi]


def load_split(feats_root: Path, split: str, meta: pd.DataFrame, max_videos: int | None):
    d = feats_root / split
    if max_videos:
        meta = meta.head(max_videos)
    X, y = [], []
    for row in tqdm(meta.itertuples(index=False), total=len(meta), desc=f"load {split}"):
        npz = d / f"{Path(row.path).stem}.npz"
        if not npz.exists():
            continue
        z = np.load(npz)
        feats = z["feats"]
        frames = z["frames"]
        af = int(z["accident_frame"])
        w = 10
        for j in range(1, len(feats)):
            X.append(windowed(feats, j, w))
            y.append(1 if int(frames[j]) >= af else 0)
    X = np.asarray(X, dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, np.asarray(y, dtype=np.int32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="config/datasets.yaml")
    ap.add_argument("--feats-root", default="D:/data/accident/motion_feats")
    ap.add_argument("--split-train", default="train")
    ap.add_argument("--split-test", default="test")
    ap.add_argument("--max-test-videos", type=int, default=None)
    ap.add_argument("--max-train-videos", type=int, default=None)
    args = ap.parse_args()

    dcfg = Config(load_yaml(args.datasets))
    meta = pd.read_csv(Path(dcfg["datasets"]["accident_bench"]["path"]) / "metadata-real.csv")
    root = Path(args.feats_root)

    Xtr, ytr = load_split(root, args.split_train, meta[meta["split_in_distribution"] == args.split_train], args.max_train_videos)
    Xte, yte = load_split(root, args.split_test, meta[meta["split_in_distribution"] == args.split_test], args.max_test_videos)
    print(f"train 样本: {len(Xtr)}  正例 {ytr.sum()}；test 样本: {len(Xte)}  正例 {yte.sum()}")

    if len(Xtr) == 0 or len(Xte) == 0:
        print("[错误] 无数据，请先运行 extract_motion_features.py")
        return

    # 类别平衡样本权重
    w_pos = len(ytr) / (2 * max(1, int(ytr.sum())))
    w_neg = len(ytr) / (2 * max(1, int((1 - ytr).sum())))
    sw = np.where(ytr == 1, w_pos, w_neg)

    results = {}

    lr = LogisticRegression(max_iter=500, C=0.1)
    lr.fit(Xtr, ytr, sample_weight=sw)
    s_lr = lr.predict_proba(Xte)[:, 1]
    results["LogReg"] = roc_auc_score(yte, s_lr)

    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4)
    hgb.fit(Xtr, ytr, sample_weight=sw)
    s_hgb = hgb.predict_proba(Xte)[:, 1]
    results["HistGB"] = roc_auc_score(yte, s_hgb)

    for name, auc in results.items():
        ap = average_precision_score(yte, s_hgb if name == "HistGB" else s_lr)
        print(f"{name}: AUC = {auc:.4f}  AP = {ap:.4f}")


if __name__ == "__main__":
    main()
