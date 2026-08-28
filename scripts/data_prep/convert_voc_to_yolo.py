"""通用 VOC(xml) -> YOLO(txt) 标注转换工具。"""
from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path


def _xml_size(xml_path: Path) -> tuple[float, float]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is not None and size.find("width") is not None and size.find("height") is not None:
        return float(size.find("width").text), float(size.find("height").text)
    raise ValueError(f"{xml_path.name} 缺少 <size><width/height> 信息")


def convert_one(xml_path: Path, classes: list[str], img_w: float | None = None, img_h: float | None = None) -> list[str]:
    if img_w is None or img_h is None:
        img_w, img_h = _xml_size(xml_path)
    root = ET.parse(xml_path).getroot()
    lines: list[str] = []
    for obj in root.iter("object"):
        name = obj.find("name").text
        if name not in classes:
            continue
        cls_id = classes.index(name)
        b = obj.find("bndbox")
        xmin = float(b.find("xmin").text)
        ymin = float(b.find("ymin").text)
        xmax = float(b.find("xmax").text)
        ymax = float(b.find("ymax").text)
        xc = (xmin + xmax) / 2.0 / img_w
        yc = (ymin + ymax) / 2.0 / img_h
        bw = (xmax - xmin) / img_w
        bh = (ymax - ymin) / img_h
        lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description="VOC 标注转 YOLO 格式")
    ap.add_argument("--xml-dir", required=True, help="VOC xml 所在目录（递归查找）")
    ap.add_argument("--out-dir", required=True, help="YOLO txt 输出目录")
    ap.add_argument("--classes", nargs="+", required=True, help="类别列表（顺序即类别 id）")
    args = ap.parse_args()

    xmls = sorted(Path(args.xml_dir).rglob("*.xml"))
    out = Path(args.out_dir)
    for xml in xmls:
        lines = convert_one(xml, args.classes)
        dst = out / (xml.stem + ".txt")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(f"已转换 {len(xmls)} 个标注 -> {out}")


if __name__ == "__main__":
    main()