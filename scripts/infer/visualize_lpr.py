"""端到端车牌识别：YOLO 检测车牌 -> LPRNet 识别字符。

用法:
    # 单图/目录/视频推理并可视化
    python scripts/infer/visualize_lpr.py --source <path> --detect runs/lpr/detect/weights/best.pt \
        --rec runs/lpr/recog/best.pt --out outputs/lpr_demo

    # 在 CCPD2020 test 集上做端到端评估（检测召回 + 整牌/字符准确率）
    python scripts/infer/visualize_lpr.py --eval-test --detect runs/lpr/detect/weights/best.pt \
        --rec runs/lpr/recog/best.pt
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(ROOT))

import yaml
from ultralytics import YOLO

from src.lpr.ccpd import parse_ccpd_name, plate_string
from src.lpr.recognition import LPRRecognizer

CROP_MARGIN = 0.06


def crop_and_recognize(img, box, recognizer):
    """按检测框裁剪（外扩）并识别，返回 (车牌字符串, 裁剪图)。"""
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = img.shape[:2]
    mx = int((x2 - x1) * CROP_MARGIN)
    my = int((y2 - y1) * CROP_MARGIN)
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(w, x2 + mx), min(h, y2 + my)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return "", crop
    return recognizer.recognize(crop), crop


def infer_image(img, detector, recognizer, conf=0.5):
    """返回 (标注图, [(box, plate), ...])。"""
    results = detector.predict(img, conf=conf, verbose=False)[0]
    annotated = img.copy()
    out = []
    for r in results.boxes:
        x1, y1, x2, y2 = r.xyxy[0].tolist()
        plate, _ = crop_and_recognize(img, (x1, y1, x2, y2), recognizer)
        cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        label = plate if plate else "?"
        cv2.putText(annotated, label, (int(x1), max(0, int(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        out.append(((int(x1), int(y1), int(x2), int(y2)), plate))
    return annotated, out


def run_demo(source, detector, recognizer, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(source)
    if src.is_dir():
        files = sorted(p for p in src.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    else:
        files = [src]
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        if img is None:
            print(f"跳过无法读取: {f}")
            continue
        annotated, dets = infer_image(img, detector, recognizer)
        dst = out_dir / (f.stem + "_lpr.jpg")
        cv2.imwrite(str(dst), annotated)
        print(f"[{i + 1}/{len(files)}] {f.name} -> {dst.name}  {dets}")
    print(f"结果保存到 {out_dir}")


def eval_test(detector, recognizer, cfg, conf=0.5):
    test_dir = ROOT / cfg["raw"]["test"]
    files = sorted(test_dir.glob("*.jpg"))
    n_det = n_iou_ok = n_plate_ok = n_char = n_char_ok = 0
    n_no_det = 0
    bad_examples = []
    for f in files:
        parsed = parse_ccpd_name(f.stem)
        gt = plate_string(parsed["char_indices"])
        img = cv2.imread(str(f))
        res = detector.predict(img, conf=conf, verbose=False)[0]
        boxes = res.boxes
        n_det += 1
        if boxes is None or len(boxes) == 0:
            n_no_det += 1
            if len(bad_examples) < 10:
                bad_examples.append((f.name, gt, "未检测到"))
            continue
        # 取置信度最高的框，检查与 GT bbox 的 IoU
        box = boxes.xyxy[0].tolist()
        iou = iou_xyxy(box, parsed["bbox"])
        if iou >= 0.5:
            n_iou_ok += 1
        pred, _ = crop_and_recognize(img, box, recognizer)
        n = max(len(gt), len(pred))
        n_char += n
        n_char_ok += sum(a == b for a, b in zip(gt, pred))
        if pred == gt:
            n_plate_ok += 1
        elif len(bad_examples) < 10:
            bad_examples.append((f.name, gt, pred))
    print(f"[lpr-e2e] test {n_det} 张")
    print(f"[lpr-e2e] 未检测到 {n_no_det} 张；检测框 IoU>=0.5 {n_iou_ok}/{n_det} = {n_iou_ok / max(n_det, 1):.4f}")
    print(f"[lpr-e2e] 端到端整牌准确率 {n_plate_ok}/{n_det} = {n_plate_ok / max(n_det, 1):.4f}")
    print(f"[lpr-e2e] 端到端字符准确率 {n_char_ok}/{n_char} = {n_char_ok / max(n_char, 1):.4f}")
    print("错误示例(前10):")
    for name, gt, pred in bad_examples:
        print(f"  {name[:60]} gt={gt} pred={pred}")


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(union, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="图片/目录/视频路径")
    ap.add_argument("--detect", default="runs/lpr/detect/weights/best.pt")
    ap.add_argument("--rec", default="runs/lpr/recog/best.pt")
    ap.add_argument("--out", default="outputs/lpr_demo")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eval-test", action="store_true", help="在 CCPD2020 test 集上端到端评估")
    args = ap.parse_args()

    with open(ROOT / "config" / "datasets.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["lpr"]

    detector = YOLO(str((ROOT / args.detect).resolve()))
    recognizer = LPRRecognizer(str((ROOT / args.rec).resolve()), device=args.device)

    if args.eval_test:
        eval_test(detector, recognizer, cfg, conf=args.conf)
        return

    if args.source is None:
        ap.error("需要 --source 或 --eval-test")
    run_demo(args.source, detector, recognizer, args.out)


if __name__ == "__main__":
    main()
