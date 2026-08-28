from __future__ import annotations

from typing import Sequence

import numpy as np

from src.tracking.byte_track import (
    ByteTrack,
    Detection,
    STrack,
    iou_distance,
)


class BoTSORT(ByteTrack):
    """ByteTrack-style association fused with ReID appearance cues."""

    def __init__(
        self,
        track_thresh: float = 0.5,
        match_thresh: float = 0.8,
        min_box_area: float = 100.0,
        max_time_lost: int = 30,
        new_track_thresh: float = 0.6,
        max_feature_history: int = 50,
        appearance_weight: float = 0.5,
        appearance_thresh: float = 0.1,
        appearance_penalty: float = 100.0,
    ) -> None:
        super().__init__(
            track_thresh=track_thresh,
            match_thresh=match_thresh,
            min_box_area=min_box_area,
            max_time_lost=max_time_lost,
            new_track_thresh=new_track_thresh,
            max_feature_history=max_feature_history,
        )
        self.appearance_weight = appearance_weight
        self.appearance_thresh = appearance_thresh
        self.appearance_penalty = appearance_penalty

    def association_cost(
        self,
        tracks: Sequence[STrack],
        detections: Sequence[Detection],
        use_appearance: bool = False,
    ) -> np.ndarray:
        iou_cost = iou_distance(tracks, detections)
        if not use_appearance:
            return iou_cost

        cost = iou_cost.copy()
        for i, track in enumerate(tracks):
            track_feature = track.mean_feature
            if track_feature is None:
                continue
            for j, detection in enumerate(detections):
                if detection.feature is None:
                    continue
                similarity = float(np.dot(track_feature, detection.feature))
                appearance_cost = np.clip(1.0 - similarity, 0.0, 2.0)
                cost[i, j] = (
                    (1.0 - self.appearance_weight) * iou_cost[i, j]
                    + self.appearance_weight * appearance_cost
                )
                if similarity < self.appearance_thresh:
                    cost[i, j] += self.appearance_penalty
        return cost
