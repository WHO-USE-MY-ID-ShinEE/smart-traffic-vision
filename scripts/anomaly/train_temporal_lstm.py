"""视频级端到端时序模型：LSTM 直接吃逐帧运动特征序列，预测当前帧是否事故后。

相比 train_temporal_model.py 的手工窗口+GBDT，这里用 LSTM 在运动特征序列上做端到端时序建模。
输入特征来自 extract_motion_features.py 的 <feats_root>/<split>/<视频名>.npz (feats: (N,4))。
标签：frames >= accident_frame 为正例（事故后）。

用法：
  python scripts/anomaly/train_temporal_lstm.py --feats-root outputs/motion_feats       --max-train-videos 80 --max-test-videos 40 --window 30 --epochs 25
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm
from src.common.config import Config, load_yaml


def load_split(feats_root: Path, split: str, meta: pd.DataFrame, max_videos, window: int):
    d = feats_root / split
    if max_videos:
        meta = meta.head(max_videos)
    X, y = [], []
    for row in tqdm(meta.itertuples(index=False), total=len(meta), desc=f"load {split}"):
        npz = d / f"{Path(row.path).stem}.npz"
        if not npz.exists():
            continue
        z = np.load(npz)
        feats = z["feats"].astype(np.float32)
        frames = z["frames"]
        af = int(z["accident_frame"])
        mu = feats.mean(0); sd = feats.std(0) + 1e-5
        feats = (feats - mu) / sd
        for j in range(len(feats)):
            lo = max(0, j - window + 1)
            seq = feats[lo:j + 1]
            if len(seq) < window:
                pad = np.zeros((window - len(seq), feats.shape[1]), dtype=np.float32)
                seq = np.vstack([pad, seq])
            X.append(seq)
            y.append(1 if int(frames[j]) >= af else 0)
    if not X:
        return np.zeros((0, window, 4), np.float32), np.zeros((0,), np.int32)
    return np.asarray(X, np.float32), np.asarray(y, np.int32)


class LSTMModel(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True, num_layers=1)
        self.fc = nn.Linear(hidden, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1]).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="config/datasets.yaml")
    ap.add_argument("--feats-root", default="outputs/motion_feats")
    ap.add_argument("--split-train", default="train")
    ap.add_argument("--split-test", default="test")
    ap.add_argument("--max-train-videos", type=int, default=None)
    ap.add_argument("--max-test-videos", type=int, default=None)
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    dcfg = Config(load_yaml(args.datasets))
    meta = pd.read_csv(Path(dcfg["violations"]["accident"]["path"]) / "metadata-real.csv")
    root = Path(args.feats_root)

    Xtr, ytr = load_split(root, args.split_train, meta[meta["split_in_distribution"] == args.split_train], args.max_train_videos, args.window)
    Xte, yte = load_split(root, args.split_test, meta[meta["split_in_distribution"] == args.split_test], args.max_test_videos, args.window)
    print(f"train {len(Xtr)} 正例 {int(ytr.sum())}；test {len(Xte)} 正例 {int(yte.sum())}")
    if len(Xtr) == 0 or len(Xte) == 0:
        print("[错误] 无数据，请先运行 extract_motion_features.py")
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = LSTMModel(Xtr.shape[-1], args.hidden).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    pos = int(ytr.sum()); neg = len(ytr) - pos
    pos_weight = torch.tensor([neg / max(1, pos)], dtype=torch.float32).to(dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    Xtr = torch.from_numpy(Xtr); ytr = torch.from_numpy(ytr).float()
    Xte = torch.from_numpy(Xte); yte = torch.from_numpy(yte).float()

    best_auc = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(Xtr), args.batch):
            idx = perm[i:i + args.batch]
            xb = Xtr[idx].to(dev); yb = ytr[idx].to(dev)
            opt.zero_grad()
            p = model(xb)
            loss = lossf(p, yb)
            loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            prob = []
            for i in range(0, len(Xte), args.batch):
                prob.append(torch.sigmoid(model(Xte[i:i + args.batch].to(dev))).cpu().numpy())
            s = np.concatenate(prob)
        auc = roc_auc_score(yte.numpy(), s)
        ap = average_precision_score(yte.numpy(), s)
        print(f"epoch {ep}/{args.epochs} loss={tot/len(Xtr):.4f} testAUC={auc:.4f} AP={ap:.4f}")
        best_auc = max(best_auc, auc)

    print(f"BEST test AUC = {best_auc:.4f}")
    out = Path("runs/anomaly/lstm_temporal.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "window": args.window, "hidden": args.hidden}, out)
    print("saved runs/anomaly/lstm_temporal.pt")


if __name__ == "__main__":
    main()
