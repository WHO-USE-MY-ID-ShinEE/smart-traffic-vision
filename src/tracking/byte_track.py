from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.tracking.kalman_filter import KalmanFilterXYAH


@dataclass
class Detection:
    tlwh: np.ndarray
    score: float
    class_id: int = 0
    feature: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.tlwh = np.asarray(self.tlwh, dtype=np.float64).reshape(4)

    @classmethod
    def from_xyxy(
        cls,
        xyxy: Sequence[float],
        score: float,
        class_id: int = 0,
        feature: Optional[np.ndarray] = None,
    ) -> "Detection":
        x1, y1, x2, y2 = xyxy
        return cls(
            tlwh=np.array([x1, y1, x2 - x1, y2 - y1]),
            score=score,
            class_id=class_id,
            feature=feature,
        )

    @property
    def xyxy(self) -> np.ndarray:
        x, y, w, h = self.tlwh
        return np.array([x, y, x + w, y + h])


def tlwh_to_xyah(tlwh: np.ndarray) -> np.ndarray:
    x, y, w, h = tlwh
    return np.array([x + w / 2, y + h / 2, w / max(h, 1e-6), h])


def xyah_to_tlwh(mean: np.ndarray) -> np.ndarray:
    cx, cy, aspect, h = mean[:4]
    w = aspect * h
    return np.array([cx - w / 2, cy - h / 2, w, h])


def bbox_ious(boxes_tlwh1: np.ndarray, boxes_tlwh2: np.ndarray) -> np.ndarray:
    if boxes_tlwh1.size == 0 or boxes_tlwh2.size == 0:
        return np.zeros((boxes_tlwh1.shape[0], boxes_tlwh2.shape[0]))
    xyxy1 = boxes_tlwh1.copy()
    xyxy1[:, 2:] += xyxy1[:, :2]
    xyxy2 = boxes_tlwh2.copy()
    xyxy2[:, 2:] += xyxy2[:, :2]

    xx1 = np.maximum(xyxy1[:, None, 0], xyxy2[None, :, 0])
    yy1 = np.maximum(xyxy1[:, None, 1], xyxy2[None, :, 1])
    xx2 = np.minimum(xyxy1[:, None, 2], xyxy2[None, :, 2])
    yy2 = np.minimum(xyxy1[:, None, 3], xyxy2[None, :, 3])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)

    area1 = (xyxy1[:, 2] - xyxy1[:, 0]) * (xyxy1[:, 3] - xyxy1[:, 1])
    area2 = (xyxy2[:, 2] - xyxy2[:, 0]) * (xyxy2[:, 3] - xyxy2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return inter / np.maximum(union, 1e-12)


def iou_distance(
    tracks: Sequence["STrack"], detections: Sequence[Detection]
) -> np.ndarray:
    if not tracks or not detections:
        return np.zeros((len(tracks), len(detections)))
    track_boxes = np.asarray([track.to_tlwh() for track in tracks])
    det_boxes = np.asarray([det.tlwh for det in detections])
    return 1.0 - bbox_ious(track_boxes, det_boxes)


def linear_assignment(
    cost_matrix: np.ndarray, threshold: float
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    if cost_matrix.size == 0:
        return (
            [],
            list(range(cost_matrix.shape[0])),
            list(range(cost_matrix.shape[1])),
        )
    rows, cols = linear_sum_assignment(cost_matrix)
    matches = []
    unmatched_rows = set(range(cost_matrix.shape[0]))
    unmatched_cols = set(range(cost_matrix.shape[1]))
    for row, col in zip(rows, cols):
        if cost_matrix[row, col] <= threshold:
            matches.append((int(row), int(col)))
            unmatched_rows.discard(int(row))
            unmatched_cols.discard(int(col))
    return matches, sorted(unmatched_rows), sorted(unmatched_cols)


class STrack:
    _count = 0

    def __init__(
        self,
        detection: Detection,
        max_feature_history: int = 50,
    ) -> None:
        self.kalman = KalmanFilterXYAH()
        self.mean, self.covariance = self.kalman.initiate(tlwh_to_xyah(detection.tlwh))
        self.tlwh = detection.tlwh.copy()
        self.score = detection.score
        self.class_id = detection.class_id
        self.state = "new"
        self.track_id = STrack.next_id()
        self.frame_id = 0
        self.start_frame = 0
        self.end_frame = 0
        self.time_since_update = 0
        self.history = deque(maxlen=50)
        self.features = deque(maxlen=max_feature_history)
        if detection.feature is not None:
            self.features.append(np.asarray(detection.feature, dtype=np.float64))

    @classmethod
    def next_id(cls) -> int:
        cls._count += 1
        return cls._count

    def activate(self, frame_id: int) -> None:
        self.state = "tracked"
        self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id
        self.end_frame = frame_id
        self.time_since_update = 0

    def predict(self) -> None:
        if self.state == "removed":
            return
        self.mean, self.covariance = self.kalman.predict(self.mean, self.covariance)

    def update(self, detection: Detection, frame_id: int) -> None:
        measurement = tlwh_to_xyah(detection.tlwh)
        self.mean, self.covariance = self.kalman.update(
            self.mean, self.covariance, measurement
        )
        self.tlwh = xyah_to_tlwh(self.mean)
        self.score = detection.score
        self.class_id = detection.class_id
        self.frame_id = frame_id
        self.end_frame = frame_id
        self.time_since_update = 0
        self.state = "tracked"
        self.is_activated = True
        self.history.append(self.tlwh.copy())
        if detection.feature is not None:
            self.features.append(np.asarray(detection.feature, dtype=np.float64))

    def mark_lost(self) -> None:
        self.state = "lost"
        self.end_frame = self.frame_id
        self.time_since_update += 1

    def mark_removed(self) -> None:
        self.state = "removed"

    def to_tlwh(self) -> np.ndarray:
        return xyah_to_tlwh(self.mean)

    def to_xyxy(self) -> np.ndarray:
        x, y, w, h = self.to_tlwh()
        return np.array([x, y, x + w, y + h])

    @property
    def mean_feature(self) -> Optional[np.ndarray]:
        if not self.features:
            return None
        mean = np.mean(np.stack(list(self.features)), axis=0)
        norm = np.linalg.norm(mean)
        return mean / (norm + 1e-12)


class ByteTrack:
    def __init__(
        self,
        track_thresh: float = 0.5,
        match_thresh: float = 0.8,
        min_box_area: float = 100.0,
        max_time_lost: int = 30,
        new_track_thresh: float = 0.6,
        max_feature_history: int = 50,
    ) -> None:
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.min_box_area = min_box_area
        self.max_time_lost = max_time_lost
        self.new_track_thresh = new_track_thresh
        self.max_feature_history = max_feature_history
        self.tracked: List[STrack] = []
        self.lost: List[STrack] = []
        self.removed: List[STrack] = []
        self.frame_id = 0

    @property
    def active_tracks(self) -> List[STrack]:
        return self.tracked

    def association_cost(
        self,
        tracks: Sequence[STrack],
        detections: Sequence[Detection],
        use_appearance: bool = False,
    ) -> np.ndarray:
        return iou_distance(tracks, detections)

    def update(self, detections: Sequence[Detection]) -> List[STrack]:
        self.frame_id += 1
        candidates = self.tracked + self.lost
        for track in candidates:
            track.predict()

        high = [det for det in detections if det.score >= self.track_thresh]
        low = [det for det in detections if self.track_thresh > det.score >= 0.1]

        refind: List[STrack] = []
        unmatched_candidates: List[int] = list(range(len(candidates)))
        unmatched_high: List[int] = list(range(len(high)))

        if high and candidates:
            dists = self.association_cost(candidates, high, use_appearance=True)
            matches, unmatched_candidates, unmatched_high = linear_assignment(
                dists, self.match_thresh
            )
            for track_idx, det_idx in matches:
                candidates[track_idx].update(high[det_idx], self.frame_id)
                refind.append(candidates[track_idx])

        unmatched_tracks = [candidates[i] for i in unmatched_candidates]
        if low and unmatched_tracks:
            dists = iou_distance(unmatched_tracks, low)
            matches, unmatched_tracks_idx, _ = linear_assignment(dists, 0.5)
            for track_idx, det_idx in matches:
                unmatched_tracks[track_idx].update(low[det_idx], self.frame_id)
                refind.append(unmatched_tracks[track_idx])
            unmatched_tracks = [unmatched_tracks[i] for i in unmatched_tracks_idx]

        newly_lost = []
        for track in unmatched_tracks:
            track.mark_lost()
            newly_lost.append(track)

        activated: List[STrack] = []
        for det_idx in unmatched_high:
            det = high[det_idx]
            area = det.tlwh[2] * det.tlwh[3]
            if det.score >= self.new_track_thresh and area >= self.min_box_area:
                track = STrack(det, max_feature_history=self.max_feature_history)
                track.activate(self.frame_id)
                activated.append(track)

        for track in self.lost:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                self.removed.append(track)

        self.tracked = [
            track for track in refind + activated if track.state == "tracked"
        ]
        self.lost = list(
            {
                track.track_id: track
                for track in self.lost + newly_lost
                if track.state == "lost"
            }.values()
        )
        return self.tracked.copy()
