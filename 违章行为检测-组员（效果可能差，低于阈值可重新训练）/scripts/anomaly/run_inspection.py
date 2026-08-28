"""运行异常事件巡检（检测 + 跟踪 + 启发式告警）。

用法：
  python scripts/anomaly/run_inspection.py --source demo.mp4
  python scripts/anomaly/run_inspection.py --source demo.mp4 --output out.mp4 --save-frames
  python scripts/anomaly/run_inspection.py --source 0 --interval-seconds 300   # 摄像头每 5 分钟巡检一轮
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import Config, load_yaml  # noqa: E402
from src.anomaly.engine import AnomalyEngine  # noqa: E402


def run_once(engine: AnomalyEngine, args) -> int:
    events = engine.run(
        source=args.source,
        output=args.output,
        show=args.show,
        max_frames=args.max_frames,
        save_frames=True if args.save_frames else None,
        frames_out=args.frames_out,
    )
    print(f"[anomaly] 本轮巡检完成，共检出异常 {len(events)} 起")
    return len(events)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/anomaly.yaml")
    ap.add_argument("--source", default=None, help="视频路径或摄像头索引，覆盖 config 中的 video.source")
    ap.add_argument("--output", default=None)
    ap.add_argument("--show", action="store_true", help="实时弹窗显示")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--save-frames", action="store_true", help="把检出异常的帧存成图片")
    ap.add_argument("--frames-out", default=None, help="异常帧输出目录")
    ap.add_argument("--interval-seconds", type=float, default=None, help="定时巡检间隔（秒），留空则只跑一轮")
    args = ap.parse_args()

    cfg = Config(load_yaml(args.config))
    engine = AnomalyEngine(cfg)

    while True:
        run_once(engine, args)
        if not args.interval_seconds:
            break
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
