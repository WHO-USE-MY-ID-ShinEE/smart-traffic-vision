"""下载 Kaggle 事故数据集（Accident Detection From CCTV Footage）。

数据集: https://www.kaggle.com/datasets/ckay16/accident-detection-from-cctv-footage
内容:   CCTV 交通事故 / 非事故帧，已划分 train / test / val。

前置准备（二选一）：
  A. 网页下载（最简单）：登录 Kaggle -> 打开上面链接 -> 点右上角 Download 按钮，解压。
  B. Kaggle CLI（可复现）：
     1) pip install kaggle
     2) Kaggle 网页 -> Settings -> API -> Create New API Token，下载 kaggle.json
     3) 放到 %USERPROFILE%/.kaggle/kaggle.json

用法（CLI 方式，自动下载并解压）：
  python scripts/data_prep/download_accident_kaggle.py --out D:/data/accident/cctv_accident
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default="ckay16/accident-detection-from-cctv-footage")
    ap.add_argument("--out", required=True, help="数据集存放目录（建议无中文路径）")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    zips = list(out.glob("*.zip"))
    if not zips:
        print(f"[1/2] 下载数据集 {args.slug} 到 {out} ...")
        subprocess.run(
            [sys.executable, "-m", "kaggle", "datasets", "download", "-d", args.slug, "-p", str(out)],
            check=True,
        )
        zips = list(out.glob("*.zip"))
    if not zips:
        raise SystemExit("未找到下载的 zip，请确认已安装 kaggle CLI 并配置好 kaggle.json")

    print("[2/2] 解压 ...")
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            zf.extractall(out)

    print("解压后的目录结构：")
    for p in sorted(out.rglob("*")):
        if p.is_dir() and not p.name.startswith("__"):
            print("  dir:", p.relative_to(out).as_posix())
    print("完成，数据集根目录:", out)


if __name__ == "__main__":
    main()