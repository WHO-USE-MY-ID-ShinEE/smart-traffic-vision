from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import load_tracking_config
from src.tracking.pipeline import YoloTrackingPipeline
from src.tracking.reid_model import load_reid_model


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv8 + tracker on a video")
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--tracker", choices=["bytetrack", "botsort"], default=None)
    parser.add_argument("--reid", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    tracking_cfg = load_tracking_config()
    tracker_type = args.tracker or tracking_cfg["tracker"]["type"]
    reid_model = load_reid_model(args.reid) if args.reid else None
    output = args.output or (
        PROJECT_ROOT / "runs/tracking" / f"{args.video.stem}_{tracker_type}.mp4"
    )

    pipeline = YoloTrackingPipeline(
        detector_path=tracking_cfg["detector"]["model_path"],
        tracker_type=tracker_type,
        reid_model=reid_model,
        conf=tracking_cfg["detector"]["conf"],
        iou=tracking_cfg["detector"]["iou"],
        classes=tracking_cfg["detector"]["classes"],
        imgsz=tracking_cfg["detector"]["imgsz"],
        device=args.device,
        tracker_cfg=tracking_cfg["tracker"],
    )
    frames = pipeline.process_video(args.video, output, args.max_frames)
    print(f"Processed {frames} frames -> {output}")


if __name__ == "__main__":
    main()
