from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.tracking.dataset import (
    VeRiReIDDataset,
    build_test_transform,
    create_query_gallery_datasets,
)
from src.tracking.reid_model import ReIDModel, auto_device


def parse_rank_index(path: Path) -> List[List[int]]:
    """VeRi gt/junk index files use 1-based gallery positions."""
    indices = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            indices.append([int(item) - 1 for item in line.split()])
    return indices


@torch.no_grad()
def extract_features(
    model: ReIDModel,
    loader: DataLoader,
    device: Optional[torch.device] = None,
):
    model.eval()
    device = device or auto_device()
    features, labels, camera_ids = [], [], []
    for images, label, camera in loader:
        embedding = model.infer(images.to(device)).cpu()
        features.append(embedding)
        labels.extend(label.tolist())
        camera_ids.extend(camera)
    return torch.cat(features).numpy(), np.asarray(labels), np.asarray(camera_ids)


def compute_rank_metrics(
    query_features: np.ndarray,
    gallery_features: np.ndarray,
    gt_indices: List[List[int]],
    junk_indices: Optional[List[List[int]]] = None,
    max_rank: int = 10,
) -> dict:
    """mAP and CMC under the standard VeRi protocol."""
    query_features = query_features / (np.linalg.norm(query_features, axis=1, keepdims=True) + 1e-12)
    gallery_features = gallery_features / (np.linalg.norm(gallery_features, axis=1, keepdims=True) + 1e-12)
    dist = 1.0 - query_features @ gallery_features.T
    dist = np.clip(dist, 0.0, 2.0)

    aps = []
    cmc = np.zeros(max_rank, dtype=np.float64)
    for q_idx in range(query_features.shape[0]):
        gt = set(gt_indices[q_idx])
        junk = set(junk_indices[q_idx]) if junk_indices else set()
        order = np.argsort(dist[q_idx])
        valid_order = [idx for idx in order if idx not in junk]

        matches = np.asarray([idx in gt for idx in valid_order], dtype=np.float64)
        if matches.sum() == 0:
            aps.append(0.0)
            continue

        tp_cum = np.cumsum(matches)
        precision = tp_cum / np.arange(1, len(valid_order) + 1)
        aps.append(float((precision * matches).sum() / matches.sum()))

        first_hit = int(np.argmax(matches))
        if first_hit < max_rank:
            cmc[first_hit:] += 1.0

    num_queries = max(1, query_features.shape[0])
    return {
        "mAP": float(np.mean(aps)) if aps else 0.0,
        "top1": float(cmc[0] / num_queries),
        "top5": float(cmc[4] / num_queries),
        "top10": float(cmc[9] / num_queries),
    }


@torch.no_grad()
def evaluate_veri(
    model: ReIDModel,
    veri_cfg: dict,
    transform=None,
    batch_size: int = 64,
    device: Optional[str] = None,
) -> dict:
    device = auto_device(device)
    query_ds, gallery_ds = create_query_gallery_datasets(
        veri_cfg, transform or build_test_transform()
    )
    query_loader = DataLoader(query_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    gallery_loader = DataLoader(gallery_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    query_features, _, _ = extract_features(model, query_loader, device)
    gallery_features, _, _ = extract_features(model, gallery_loader, device)
    gt_indices = parse_rank_index(veri_cfg["gt_index"])
    junk_indices = parse_rank_index(veri_cfg["jk_index"])
    return compute_rank_metrics(query_features, gallery_features, gt_indices, junk_indices)


@torch.no_grad()
def evaluate_split(
    model: ReIDModel,
    loader: DataLoader,
    device: Optional[str] = None,
    max_rank: int = 10,
) -> dict:
    """Validate inside the train split; same-camera and self images are junk."""
    features, labels, camera_ids = extract_features(model, loader, device)
    gt_indices, junk_indices = [], []
    for idx in range(features.shape[0]):
        same_id = np.flatnonzero(labels == labels[idx])
        junk = same_id[camera_ids[same_id] == camera_ids[idx]].tolist()
        junk.append(idx)
        gt = [i for i in same_id.tolist() if i != idx and camera_ids[i] != camera_ids[idx]]
        gt_indices.append(gt)
        junk_indices.append(junk)
    return compute_rank_metrics(features, features, gt_indices, junk_indices, max_rank=max_rank)
