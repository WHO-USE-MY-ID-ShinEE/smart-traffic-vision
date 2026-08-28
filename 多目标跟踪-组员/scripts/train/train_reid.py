from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import get_veri_config, load_tracking_config
from src.tracking.evaluate import evaluate_veri
from src.tracking.reid_model import load_reid_model
from src.tracking.trainer import train_reid


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a VeRi vehicle ReID model")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--eval-only", type=Path, default=None)
    args = parser.parse_args()

    veri_cfg = get_veri_config()
    tracking_cfg = load_tracking_config()

    if args.eval_only is not None:
        model = load_reid_model(args.eval_only)
        metrics = evaluate_veri(model, veri_cfg)
        print(metrics)
        return

    model, history = train_reid(
        veri_cfg=veri_cfg,
        tracking_cfg=tracking_cfg,
        epochs=args.epochs,
        device=args.device,
    )
    print("Training history:", history[-1])
    metrics = evaluate_veri(model, veri_cfg)
    print("VeRi official test:", metrics)


if __name__ == "__main__":
    main()
