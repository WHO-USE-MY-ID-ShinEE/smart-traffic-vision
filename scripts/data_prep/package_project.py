"""打包项目（除数据外）为 zip，便于交接。

默认包含：src/config/scripts/tests + models 必需权重 + yolov8n.pt + requirements.txt
默认排除：README/ROADMAP/HANDOFF（--with-docs 可带上）、runs/outputs/D:\\data/__pycache__/*.cache/models/resnet18.pth

用法：python scripts/data_prep/package_project.py --out D:/data/project_ks_lite.zip
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def add_dir(zf: zipfile.ZipFile, src: Path, arc_prefix: str) -> None:
    for p in sorted(src.rglob("*")):
        if p.is_dir():
            continue
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        zf.write(p, f"{arc_prefix}/{p.relative_to(src).as_posix()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="D:/data/project_ks_lite.zip")
    ap.add_argument("--with-docs", action="store_true", help="包含 README/ROADMAP/HANDOFF")
    ap.add_argument("--with-resnet", action="store_true", help="包含 models/resnet18.pth（46MB）")
    ap.add_argument("--with-resnet-cls", action="store_true", help="包含 runs/accident_cls/resnet_accident/best.pt（43MB）")
    ap.add_argument("--with-demo", action="store_true", help="包含演示视频 outputs/pipeline_clear_v18.mp4（96MB）")
    args = ap.parse_args()

    out = Path(args.out)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for d in ("src", "config", "scripts", "tests"):
            add_dir(zf, ROOT / d, d)
        zf.write(ROOT / "requirements.txt", "requirements.txt")
        zf.write(ROOT / "yolov8n.pt", "yolov8n.pt")
        zf.write(ROOT / "models" / "traffic_light_s2tld.pt", "models/traffic_light_s2tld.pt")
        zf.write(ROOT / "models" / "vehicle_synthetic.pt", "models/vehicle_synthetic.pt")
        if args.with_resnet and (ROOT / "models" / "resnet18.pth").exists():
            zf.write(ROOT / "models" / "resnet18.pth", "models/resnet18.pth")
        if args.with_resnet_cls and (ROOT / "runs" / "accident_cls" / "resnet_accident" / "best.pt").exists():
            zf.write(ROOT / "runs" / "accident_cls" / "resnet_accident" / "best.pt",
                     "runs/accident_cls/resnet_accident/best.pt")
        if args.with_demo and (ROOT / "outputs" / "pipeline_clear_v18.mp4").exists():
            zf.write(ROOT / "outputs" / "pipeline_clear_v18.mp4", "outputs/pipeline_clear_v18.mp4")
        if args.with_docs:
            for f in ("README.md", "ROADMAP.md", "HANDOFF.md"):
                if (ROOT / f).exists():
                    zf.write(ROOT / f, f)
    print(f"打包完成: {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
