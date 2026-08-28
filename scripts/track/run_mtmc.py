from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import get_veri_config, load_tracking_config
from src.tracking.mtmc import (
    build_veri_tracklets,
    camera_distance_matrix,
    evaluate_tracklet_matches,
    link_tracklets,
)
from src.tracking.reid_model import load_reid_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VeRi cross-camera tracklet matching")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "runs/tracking/reid/veri_reid_best.pth",
    )
    parser.add_argument("--max-tracklets", type=int, default=None)
    parser.add_argument("--max-frames-per-track", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    veri_cfg = get_veri_config()
    tracking_cfg = load_tracking_config()
    mtmc_cfg = tracking_cfg["mtmc"]
    model = load_reid_model(args.checkpoint, device=args.device)

    batch_size = args.batch_size or mtmc_cfg.get("batch_size", 64)
    tracklets = build_veri_tracklets(
        veri_cfg,
        model,
        batch_size=batch_size,
        max_tracklets=args.max_tracklets,
        max_frames_per_track=args.max_frames_per_track,
        device=args.device,
    )
    matches, global_ids = link_tracklets(
        tracklets,
        threshold=mtmc_cfg.get("link_threshold", 0.35),
        camera_prior_weight=mtmc_cfg.get("camera_prior_weight", 0.2),
        camera_distance=camera_distance_matrix(veri_cfg),
    )
    metrics = evaluate_tracklet_matches(tracklets, matches)
    metrics["tracklets"] = len(tracklets)
    metrics["unique_global_ids"] = len(set(global_ids))

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
