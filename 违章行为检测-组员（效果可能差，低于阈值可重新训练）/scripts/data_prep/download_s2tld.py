"""下载/整理 S2TLD 信号灯数据集为 YOLO 格式。

数据源：
  - Hugging Face: https://huggingface.co/datasets/yangxue/S2TLD
  - 百度网盘:     https://pan.baidu.com/s/1pUSu_f_AWp1Kww3D3koh3g （提取码 zotv）
  - OneDrive:     https://1drv.ms/u/s!Akhz5L4oxpUGiX2BR8RRl4B-XJ4I?e=fFFkll

用法：
  # 已手动下载图片与 VOC 标注后，直接整理为 YOLO 格式：
  python scripts/data_prep/download_s2tld.py --images <图片目录> --annots <xml目录> --out datasets/traffic_light/s2tld
"""
from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

CLASSES = ["red", "green", "yellow", "off", "wait_on"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _convert_one(xml_path: Path) -> list[str]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None or size.find("width") is None:
        raise ValueError(f"{xml_path.name} 缺少 <size> 信息")
    w = float(size.find("width").text)
    h = float(size.find("height").text)
    lines: list[str] = []
    for obj in root.iter("object"):
        name = obj.find("name").text
        if name not in CLASSES:
            continue
        cid = CLASSES.index(name)
        b = obj.find("bndbox")
        xmin = float(b.find("xmin").text)
        ymin = float(b.find("ymin").text)
        xmax = float(b.find("xmax").text)
        ymax = float(b.find("ymax").text)
        xc = (xmin + xmax) / 2.0 / w
        yc = (ymin + ymax) / 2.0 / h
        bw = (xmax - xmin) / w
        bh = (ymax - ymin) / h
        lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines


def _find_by_stem(root: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        hit = list(root.rglob(stem + ext))
        if hit:
            return hit[0]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="图片目录（递归查找）")
    ap.add_argument("--annots", required=True, help="VOC xml 目录（递归查找）")
    ap.add_argument("--out", required=True, help="YOLO 格式输出目录")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    images_root = Path(args.images)
    annots_root = Path(args.annots)
    out = Path(args.out)

    xmls = sorted(annots_root.rglob("*.xml"))
    if not xmls:
        raise SystemExit(f"在 {annots_root} 未找到任何 xml 标注文件")

    items: list[tuple[Path, Path]] = []
    for xml in xmls:
        img = _find_by_stem(images_root, xml.stem)
        if img is None:
            print(f"[skip] 未找到图片: {xml.name}")
            continue
        items.append((img, xml))

    rng = random.Random(args.seed)
    rng.shuffle(items)
    n_val = max(1, int(len(items) * args.val_ratio))
    val_items, train_items = items[:n_val], items[n_val:]

    for split, subset in (("train", train_items), ("val", val_items)):
        for img, xml in subset:
            dst_img = out / "images" / split / img.name
            dst_lbl = out / "labels" / split / (xml.stem + ".txt")
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, dst_img)
            dst_lbl.write_text("\n".join(_convert_one(xml)) + "\n", encoding="utf-8")

    names = {i: c for i, c in enumerate(CLASSES)}
    data_yaml = (
        f"path: {out.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in names.items())
    )
    (out / "dataset.yaml").write_text(data_yaml, encoding="utf-8")

    print(f"完成：train={len(train_items)} val={len(val_items)}")
    print(f"dataset.yaml 已生成: {out / 'dataset.yaml'}")


if __name__ == "__main__":
    main()