from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

from src.tracking.dataset import build_test_transform
from src.tracking.reid_model import ReIDModel, auto_device


@dataclass
class Tracklet:
    camera_id: str
    local_id: str
    vehicle_id: str
    images: List[Path]
    feature: Optional[np.ndarray] = None


def parse_test_tracks(track_file: Path, image_dir: Path) -> List[Tracklet]:
    tracklets = []
    for line in Path(track_file).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        track_id = parts[0]
        _, camera_id, _ = track_id.split("_", 2)
        vehicle_id = track_id.split("_", 1)[0]
        tracklets.append(
            Tracklet(
                camera_id=camera_id,
                local_id=track_id,
                vehicle_id=vehicle_id,
                images=[image_dir / name for name in parts[1:]],
            )
        )
    return tracklets


@torch.no_grad()
def extract_tracklet_features(
    tracklet: Tracklet,
    model: ReIDModel,
    transform=None,
    batch_size: int = 64,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    device = device or auto_device()
    transform = transform or build_test_transform()
    model.eval()
    features = []
    for start in range(0, len(tracklet.images), batch_size):
        batch_images = []
        for image_path in tracklet.images[start : start + batch_size]:
            image = Image.open(image_path).convert("RGB")
            batch_images.append(transform(image))
        batch = torch.stack(batch_images).to(device)
        features.append(model.infer(batch).cpu().numpy())
    if not features:
        return np.zeros((model.feature_dim,), dtype=np.float64)
    mean = np.mean(np.concatenate(features, axis=0), axis=0)
    norm = np.linalg.norm(mean)
    return mean / (norm + 1e-12)


def build_veri_tracklets(
    veri_cfg: dict,
    model: ReIDModel,
    transform=None,
    batch_size: int = 64,
    max_tracklets: Optional[int] = None,
    max_frames_per_track: Optional[int] = None,
    device: Optional[str] = None,
) -> List[Tracklet]:
    device = auto_device(device)
    tracklets = parse_test_tracks(veri_cfg["test_track"], veri_cfg["image_test"])
    if max_tracklets is not None:
        tracklets = tracklets[:max_tracklets]
    if max_frames_per_track is not None:
        for tracklet in tracklets:
            tracklet.images = tracklet.images[:max_frames_per_track]

    for tracklet in tqdm(tracklets, desc="Extracting tracklet ReID features"):
        tracklet.feature = extract_tracklet_features(
            tracklet, model, transform, batch_size, device
        )
    return tracklets


def camera_distance_matrix(veri_cfg: dict) -> Tuple[np.ndarray, Dict[str, int]]:
    camera_ids = [
        f"c{int(item):03d}"
        for item in Path(veri_cfg["camera_ids"]).read_text(encoding="utf-8").split()
    ]
    matrix = np.loadtxt(veri_cfg["camera_dist"], dtype=np.float64)
    camera_to_index = {camera_id: idx for idx, camera_id in enumerate(camera_ids)}
    return matrix, camera_to_index


class _DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, node: int) -> int:
        while self.parent[node] != node:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def link_tracklets(
    tracklets: Sequence[Tracklet],
    threshold: float = 0.35,
    camera_prior_weight: float = 0.0,
    camera_distance: Optional[Tuple[np.ndarray, Dict[str, int]]] = None,
) -> Tuple[List[Tuple[int, int, float]], List[int]]:
    features = np.stack([tracklet.feature for tracklet in tracklets])
    features = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)
    reid_distance = np.clip(1.0 - features @ features.T, 0.0, 2.0)

    by_camera: Dict[str, List[int]] = defaultdict(list)
    for idx, tracklet in enumerate(tracklets):
        by_camera[tracklet.camera_id].append(idx)

    camera_matrix = None
    camera_map = None
    if camera_distance is not None:
        camera_matrix, camera_map = camera_distance
        if camera_matrix.max() > 0:
            camera_matrix = camera_matrix / camera_matrix.max()

    dsu = _DisjointSet(len(tracklets))
    matches: List[Tuple[int, int, float]] = []
    cameras = sorted(by_camera)

    for cam_a_idx in range(len(cameras)):
        for cam_b_idx in range(cam_a_idx + 1, len(cameras)):
            indices_a = by_camera[cameras[cam_a_idx]]
            indices_b = by_camera[cameras[cam_b_idx]]
            dist = reid_distance[np.ix_(indices_a, indices_b)]
            effective_threshold = threshold

            if camera_matrix is not None and camera_map is not None:
                normalized = camera_matrix[
                    camera_map[cameras[cam_a_idx]], camera_map[cameras[cam_b_idx]]
                ]
                dist = dist + camera_prior_weight * normalized
                effective_threshold = threshold + camera_prior_weight * normalized

            rows, cols = linear_sum_assignment(dist)
            for row, col in zip(rows, cols):
                if dist[row, col] <= effective_threshold:
                    matches.append(
                        (indices_a[int(row)], indices_b[int(col)], float(dist[row, col]))
                    )
                    dsu.union(indices_a[int(row)], indices_b[int(col)])

    global_ids = [dsu.find(idx) for idx in range(len(tracklets))]
    return matches, global_ids


def evaluate_tracklet_matches(
    tracklets: Sequence[Tracklet],
    matches: Sequence[Tuple[int, int, float]],
) -> dict:
    predicted = {(min(i, j), max(i, j)) for i, j, _ in matches}
    positive = set()
    for i in range(len(tracklets)):
        for j in range(i + 1, len(tracklets)):
            if (
                tracklets[i].camera_id != tracklets[j].camera_id
                and tracklets[i].vehicle_id == tracklets[j].vehicle_id
            ):
                positive.add((i, j))

    true_positive = len(predicted & positive)
    precision = true_positive / max(1, len(predicted))
    recall = true_positive / max(1, len(positive))
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    return {
        "predicted_links": len(predicted),
        "ground_truth_links": len(positive),
        "true_positive": true_positive,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
