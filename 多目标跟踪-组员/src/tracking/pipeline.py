from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from src.tracking.bot_sort import BoTSORT
from src.tracking.byte_track import ByteTrack, Detection
from src.tracking.dataset import build_test_transform
from src.tracking.reid_model import ReIDModel, auto_device


class YoloTrackingPipeline:
    """YOLOv8 detection + ByteTrack/BoT-SORT single-camera tracking."""

    def __init__(
        self,
        detector_path: str = "yolov8n.pt",
        tracker_type: str = "bytetrack",
        reid_model: Optional[ReIDModel] = None,
        conf: float = 0.35,
        iou: float = 0.7,
        classes: Optional[Sequence[int]] = (2, 5, 7),
        imgsz: int = 640,
        device: Optional[str] = None,
        tracker_cfg: Optional[dict] = None,
    ) -> None:
        self.detector = YOLO(str(detector_path))
        self.conf = conf
        self.iou = iou
        self.classes = list(classes) if classes is not None else None
        self.imgsz = imgsz
        self.device = auto_device(device)
        self.reid_model = reid_model
        if self.reid_model is not None:
            self.reid_model.to(self.device).eval()
        self.reid_transform = build_test_transform()

        tracker_cfg = tracker_cfg or {}
        tracker_kwargs = dict(
            track_thresh=tracker_cfg.get("track_thresh", 0.5),
            match_thresh=tracker_cfg.get("match_thresh", 0.8),
            min_box_area=tracker_cfg.get("min_box_area", 100.0),
            max_time_lost=tracker_cfg.get("max_time_lost", 30),
            new_track_thresh=tracker_cfg.get("new_track_thresh", 0.6),
            max_feature_history=tracker_cfg.get("max_feature_history", 50),
        )
        if tracker_type == "botsort":
            self.tracker = BoTSORT(**tracker_kwargs)
        else:
            self.tracker = ByteTrack(**tracker_kwargs)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        result = self.detector.predict(
            frame,
            conf=self.conf,
            iou=self.iou,
            classes=self.classes,
            imgsz=self.imgsz,
            verbose=False,
        )[0]
        detections = []
        for box in result.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            score = float(box.conf[0])
            class_id = int(box.cls[0])
            detections.append(
                Detection.from_xyxy(xyxy, score=score, class_id=class_id)
            )
        if self.reid_model is not None and detections:
            self._attach_reid_features(frame, detections)
        return detections

    @torch.no_grad()
    def _attach_reid_features(
        self, frame: np.ndarray, detections: Sequence[Detection]
    ) -> None:
        height, width = frame.shape[:2]
        for detection in detections:
            x1, y1, x2, y2 = detection.xyxy
            x1 = max(0, int(round(x1)))
            y1 = max(0, int(round(y1)))
            x2 = min(width, int(round(x2)))
            y2 = min(height, int(round(y2)))
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            tensor = self.reid_transform(image).unsqueeze(0).to(self.device)
            detection.feature = (
                self.reid_model.infer(tensor)[0].cpu().numpy()
            )

    def process_frame(self, frame: np.ndarray):
        detections = self.detect(frame)
        tracks = self.tracker.update(detections)
        annotated = self.draw(frame, tracks)
        return annotated, tracks, detections

    def draw(self, frame: np.ndarray, tracks) -> np.ndarray:
        annotated = frame.copy()
        palette = [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 0),
            (255, 0, 255),
            (0, 255, 255),
            (128, 0, 255),
            (0, 128, 255),
        ]
        for track in tracks:
            if track.state != "tracked":
                continue
            x1, y1, x2, y2 = track.to_xyxy()
            color = palette[track.track_id % len(palette)]
            cv2.rectangle(
                annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2
            )
            label = f"ID {track.track_id} {track.score:.2f}"
            cv2.putText(
                annotated,
                label,
                (int(x1), max(16, int(y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )
        return annotated

    def process_video(
        self,
        input_path: Path,
        output_path: Optional[Path] = None,
        max_frames: Optional[int] = None,
    ) -> int:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = None
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )

        frame_count = 0
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames is not None and frame_count >= max_frames):
                break
            annotated, _, _ = self.process_frame(frame)
            if writer is not None:
                writer.write(annotated)
            frame_count += 1

        cap.release()
        if writer is not None:
            writer.release()
        return frame_count

    def process_image_dir(
        self, input_dir: Path, output_dir: Path
    ) -> List[Path]:
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        for image_path in sorted(input_dir.glob("*")):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            frame = cv2.imread(str(image_path))
            if frame is None:
                continue
            annotated, _, _ = self.process_frame(frame)
            out_path = output_dir / image_path.name
            cv2.imwrite(str(out_path), annotated)
            saved.append(out_path)
        return saved
