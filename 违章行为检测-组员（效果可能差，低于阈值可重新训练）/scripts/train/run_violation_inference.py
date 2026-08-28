"""运行违章识别引擎（检测 + 跟踪 + 时空规则）。

用法：
  python scripts/train/run_violation_inference.py --source demo.mp4
  python scripts/train/run_violation_inference.py --source demo.mp4 --output out.mp4 --save-frames
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import Config, load_yaml  # noqa: E402
from src.violation.engine import ViolationEngine  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/violation.yaml")
    ap.add_argument("--source", default=None, help="视频路径或摄像头索引，覆盖 config 中的 video.source")
    ap.add_argument("--output", default=None)
    ap.add_argument("--show", action="store_true", help="实时弹窗显示")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--save-frames", action="store_true", help="把检出违章的帧存成图片")
    ap.add_argument("--frames-out", default=None, help="违章帧输出目录（默认 outputs/violation_frames）")
    args = ap.parse_args()

    cfg = Config(load_yaml(args.config))
    engine = ViolationEngine(cfg)
    events = engine.run(
        source=args.source,
        output=args.output,
        show=args.show,
        max_frames=args.max_frames,
        save_frames=True if args.save_frames else None,
        frames_out=args.frames_out,
    )
    print(f"共检出违章 {len(events)} 起")


if __name__ == "__main__":
    main()