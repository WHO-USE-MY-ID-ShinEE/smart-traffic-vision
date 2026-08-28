"""训练短时流量预测 LSTM 模型，并与历史均值基线对比(MAE/RMSE)。

用法: python scripts/train/train_traffic_forecast.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

from src.traffic_forecast.data import build_series
from src.traffic_forecast.model import TrafficLSTM, baseline_forecast, make_windows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/traffic_flow/nyc_tlc")
    ap.add_argument("--freq", default="15min")
    ap.add_argument("--window", type=int, default=96)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--out", default="runs/traffic_forecast")
    args = ap.parse_args()

    series = build_series(args.root, args.freq)
    vals = series.to_numpy().astype(np.float32)
    n = len(vals)
    split = int(n * 0.9)

    mu = vals[:split].mean()
    sd = vals[:split].std() + 1e-6
    norm = (vals - mu) / sd

    Xtr, ytr = make_windows(norm[:split], args.window, args.horizon, args.stride)
    Xte, yte = make_windows(norm[split:], args.window, args.horizon, 1)
    print(f"[data] total={n} train_pts={len(Xtr)} test_pts={len(Xte)} window={args.window} horizon={args.horizon}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TrafficLSTM(1, args.hidden, 2, args.horizon).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.MSELoss()
    model.train()
    Xt = torch.from_numpy(Xtr).unsqueeze(-1).to(device)
    yt = torch.from_numpy(ytr).to(device)
    ds = torch.utils.data.TensorDataset(Xt, yt)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True)
    for ep in range(1, args.epochs + 1):
        total = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * xb.size(0)
        if ep % 10 == 0 or ep == 1:
            print(f"[train] epoch {ep}/{args.epochs} mse={total / len(yt):.4f}")

    model.eval()
    with torch.no_grad():
        xte = torch.from_numpy(Xte).unsqueeze(-1).to(device)
        pred_norm = model(xte).cpu().numpy()
    true = yte * sd + mu
    pred = pred_norm * sd + mu

    base_norm = baseline_forecast(Xte, args.horizon)
    base = base_norm * sd + mu

    def metrics(p, t):
        mae = np.abs(p - t)
        rmse = np.sqrt(((p - t) ** 2).mean(axis=0))
        return mae.mean(axis=0), rmse

    pred_mae, pred_rmse = metrics(pred, true)
    base_mae, base_rmse = metrics(base, true)
    steps = [f"{s}min" for s in [15, 30, 45, 60][: args.horizon]]
    print("\n[MAE]  model: " + " ".join(f"{s}={v:.1f}" for s, v in zip(steps, pred_mae)))
    print("[MAE]  base : " + " ".join(f"{s}={v:.1f}" for s, v in zip(steps, base_mae)))
    print("[RMSE] model: " + " ".join(f"{s}={v:.1f}" for s, v in zip(steps, pred_rmse)))
    print("[RMSE] base : " + " ".join(f"{s}={v:.1f}" for s, v in zip(steps, base_rmse)))
    overall_model = float(np.mean(pred_mae))
    overall_base = float(np.mean(base_mae))
    print(f"[result] MAE model={overall_model:.2f} base={overall_base:.2f} "
          f"improve={100 * (1 - overall_model / max(overall_base, 1e-6)):.1f}%")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mu": float(mu), "sd": float(sd),
                "window": args.window, "horizon": args.horizon, "freq": args.freq},
               out / "model.pt")
    recent = norm[-args.window:].astype(np.float32)
    np.save(out / "recent_window.npy", recent)
    (out / "metrics.json").write_text(json.dumps({
        "overall_mae_model": overall_model, "overall_mae_base": overall_base,
        "improve": overall_model / max(overall_base, 1e-6),
        "mae_model": [float(v) for v in pred_mae], "mae_base": [float(v) for v in base_mae],
        "rmse_model": [float(v) for v in pred_rmse], "rmse_base": [float(v) for v in base_rmse],
        "steps": steps, "total_points": int(n)}, indent=2), encoding="utf-8")
    print(f"[saved] model -> {out / 'model.pt'}")


if __name__ == "__main__":
    main()