"""CADP 事故数据集：下载指引 + 目录校验 + 视频抽帧。

数据源（需手动下载，无直链）：
  - 项目主页: https://ankitshah009.github.io/accident_forecasting_traffic_camera
  - GitHub:   https://github.com/ankitshah009/accident_forecasting_traffic_camera

下载后请保持如下结构（按你本机位置修改 config/datasets.yaml 的 accident.path）：
  <accident.path>/
    videos/          # 原始 mp4/avi 视频片段
    annotations/     # 官方标注（json/csv）

用法：
  python scripts/data_prep/download_cadp.py --root datasets/accident/cadp --validate
  python scripts/data_prep/download_cadp.py --root datasets/accident/cadp --extract-frames --fps 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".flv", ".ts"}


def validate(root: Path) -> None:
    videos = root / "videos"
    if not videos.is_dir():
        print(f"[warn] 未找到 videos/ 目录: {videos}")
        return
    files = [p for p in videos.rglob("*") if p.suffix.lower() in VIDEO_EXTS]
    print(f"发现视频 {len(files)} 个")
    for f in files[:10]:
        print("  -", f.name)


def extract_frames(root: Path, fps: int) -> None:
    import cv2  # 延迟导入
    videos = root / "videos"
    out_root = root / "frames"
    for v in sorted(videos.rglob("*")):
        if v.suffix.lower() not in VIDEO_EXTS:
            continue
        cap = cv2.VideoCapture(str(v))
        vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, round(vfps / fps))
        out_dir = out_root / v.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        i = 0
        saved = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                cv2.imwrite(str(out_dir / f"{saved:06d}.jpg"), frame)
                saved += 1
            i += 1
        cap.release()
        print(f"{v.name}: 抽取 {saved} 帧")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--extract-frames", action="store_true")
    ap.add_argument("--fps", type=int, default=5)
    args = ap.parse_args()

    root = Path(args.root)
    if args.validate:
        validate(root)
    if args.extract_frames:
        extract_frames(root, args.fps)
    if not args.validate and not args.extract_frames:
        print("请指定 --validate 或 --extract-frames；数据下载请参见文件头部说明。")


if __name__ == "__main__":
    main()