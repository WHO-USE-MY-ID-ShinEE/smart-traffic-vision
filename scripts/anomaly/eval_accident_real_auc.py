"""在 ACCIDENT 真实集上评估「时序定位」AUC（步骤 7 验收：AUC >= 0.80）。

三种打分方式：
1) 默认：方案 B 启发式帧级异常得分 AnomalyHeuristics.score(tracks)，无需训练。
2) --weights <分类器.pt>：ultralytics YOLOv8-cls 概率（train_accident_classifier.py 产物）。
3) --resnet <best.pt>：torchvision ResNet18 分类概率（train_accident_resnet.py 产物）；
   加 --fuse 则与运动启发式得分做 0.5/0.5 融合。

标签规则：metadata-real.csv 的 accident_frame 起为事故帧（正例），之前为负例。

用法（cmd，项目根目录）：
  conda activate ks
  python scripts/anomaly/eval_accident_real_auc.py --split test --limit-videos 100 --stride 2 --smooth 30
  python scripts/anomaly/eval_accident_real_auc.py --split test --resnet runs/accident_cls/resnet_accident/best.pt --fuse --limit-videos 100 --stride 2 --smooth 30
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from src.anomaly.engine import AnomalyEngine  # noqa: E402
from src.common.config import Config, load_yaml  # noqa: E402


def build_resnet(path: str):
    import torch
    from torchvision import models as tv_models
    model = tv_models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="config/datasets.yaml")
    ap.add_argument("--anomaly-config", default="config/anomaly.yaml")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--limit-videos", type=int, default=None, help="最多评估多少个视频（调试用）")
    ap.add_argument("--max-frames", type=int, default=0, help="每个视频最多处理帧数，0=全部")
    ap.add_argument("--stride", type=int, default=1, help="每隔 N 帧采样一次（提速）")
    ap.add_argument("--smooth", type=int, default=0, help="按 N 帧窗口对得分做移动平均（去抖动），0=不平滑")
    ap.add_argument("--rel-window", type=int, default=0, help="use score rise vs previous N-frame baseline (accident burst); 0=off")
    ap.add_argument("--weights", default=None, help="ultralytics YOLOv8-cls 权重")
    ap.add_argument("--resnet", default=None, help="torchvision ResNet18 权重（state_dict）")
    ap.add_argument("--fuse", action="store_true", help="分类概率与运动启发式得分 0.5/0.5 融合（需 --resnet 或 --weights）")
    args = ap.parse_args()

    dcfg = Config(load_yaml(args.datasets))
    root = Path(dcfg["violations"]["accident"]["path"])
    meta_path = root / "metadata-real.csv"
    if not meta_path.exists():
        print(f"[错误] 找不到 {meta_path}，请先下载 ACCIDENT 并解压到 {root}")
        return

    classifier = None
    resnet = None
    accident_idx = 0
    if args.weights:
        from ultralytics import YOLO
        classifier = YOLO(args.weights)
        names = classifier.names if hasattr(classifier, "names") else {}
        accident_idx = next((i for i, n in names.items() if str(n).lower() == "accident"), 0)
        print(f"使用 YOLOv8-cls: {args.weights}（Accident 类索引={accident_idx}）")
    if args.resnet:
        resnet = build_resnet(args.resnet)
        print(f"使用 ResNet18: {args.resnet}")

    need_motion = (classifier is None and resnet is None) or args.fuse
    engine = AnomalyEngine(Config(load_yaml(args.anomaly_config))) if need_motion else None
    print(f"评估视频数: {len(pd.read_csv(meta_path)[pd.read_csv(meta_path)['split_in_distribution'] == args.split])}"
          f"（split={args.split}，目录: {root / 'real_videos'}）")

    meta = pd.read_csv(meta_path)
    meta = meta[meta["split_in_distribution"] == args.split].reset_index(drop=True)
    if args.limit_videos:
        meta = meta.head(args.limit_videos)

    scores: list[float] = []
    labels: list[int] = []
    skipped = 0

    for row in tqdm(meta.itertuples(index=False), total=len(meta), desc="处理视频"):
        if engine is not None:
            engine._burst.reset()   # 每个视频前重置运动基线，避免尺寸不匹配
        video = root / row.path
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            skipped += 1
            print(f"  跳过无法打开: {video}")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        af = int(row.accident_frame)
        i = 0
        v_scores: list[float] = []
        v_labels: list[int] = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if i % args.stride == 0:
                    ts = i / fps
                    sc: float | None = None
                    if classifier is not None:
                        probs = classifier.predict(frame, verbose=False)[0].probs
                        sc = float(probs.data[accident_idx].item())
                    elif resnet is not None:
                        sc = resnet_prob(resnet, frame)
                    if engine is not None and (sc is None or args.fuse):
                        tracks, _ = engine.process_frame(frame, i, ts)
                        ms = float(engine.heuristics.score(tracks))
                        sc = ms if sc is None else 0.5 * sc + 0.5 * ms
                    v_scores.append(sc)
                    v_labels.append(1 if i >= af else 0)
                i += 1
                if args.max_frames and i >= args.max_frames:
                    break
        finally:
            cap.release()
        if args.smooth > 0 and v_scores:
            win = max(1, args.smooth)
            sm = []
            for k in range(len(v_scores)):
                lo = max(0, k - win // 2)
                hi = min(len(v_scores), k + win // 2 + 1)
                sm.append(sum(v_scores[lo:hi]) / (hi - lo))
            v_scores = sm
        if args.rel_window > 0 and v_scores:
            w = args.rel_window
            rel = []
            for k in range(len(v_scores)):
                base = sum(v_scores[max(0, k - w):k]) / max(1, min(k, w))
                rel.append(max(0.0, v_scores[k] - base))
            v_scores = rel
        scores.extend(v_scores)
        labels.extend(v_labels)
        if engine is not None:
            engine.tracker.tracks = []
            engine.heuristics.reset()

    if skipped:
        print(f"跳过 {skipped} 个无法打开的视频")

    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(np.unique(y)) < 2:
        print("[提示] 标签只有一类，无法计算 AUC（可调大 --limit-videos 或换 --split）")
        return
    print(f"总帧数={len(y)}  正例帧(事故后)={int(y.sum())}  负例帧(事故前)={int((1 - y).sum())}")
    print(f"AUC = {roc_auc_score(y, s):.4f}")
    print(f"AP  = {average_precision_score(y, s):.4f}")


def resnet_prob(model, frame: np.ndarray) -> float:
    import torch
    from torchvision import transforms as tv_transforms
    tf = tv_transforms.Compose([
        tv_transforms.Resize(256),
        tv_transforms.CenterCrop(224),
        tv_transforms.ToTensor(),
        tv_transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    x = tf(tv_transforms.functional.to_pil_image(img)).unsqueeze(0)
    if torch.cuda.is_available():
        x = x.cuda()
    with torch.no_grad():
        p = torch.softmax(model(x), dim=1)[0, 0].item()
    return p


if __name__ == "__main__":
    main()
