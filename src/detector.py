"""Intrusion detection engine using motion pre-filter and YOLO person detection."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import DetectionConfig
from src.zones import ZoneManager


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]
    confidence: float
    class_id: int
    class_name: str
    zone: str | None = None


class IntrusionDetector:
    """Two-stage detector: motion triggers YOLO inference to save compute."""

    def __init__(self, config: DetectionConfig, zone_manager: ZoneManager):
        self.config = config
        self.zone_manager = zone_manager
        self.model = YOLO(config.model)
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=config.motion_threshold, detectShadows=True
        )

    def detect_motion(self, frame: np.ndarray) -> tuple[bool, np.ndarray]:
        fg_mask = self.bg_subtractor.apply(frame)
        _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        thresh = cv2.dilate(thresh, np.ones((7, 7), np.uint8), iterations=2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        motion_detected = any(
            cv2.contourArea(c) >= self.config.min_motion_area for c in contours
        )
        return motion_detected, thresh

    def detect_persons(self, frame: np.ndarray) -> list[Detection]:
        results = self.model(
            frame,
            conf=self.config.confidence,
            classes=self.config.target_classes,
            verbose=False,
        )

        detections: list[Detection] = []
        for result in results:
            names = result.names
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                bbox = (x1, y1, x2, y2)

                if not self.zone_manager.is_intrusion(bbox, frame.shape):
                    continue

                detections.append(
                    Detection(
                        bbox=bbox,
                        confidence=conf,
                        class_id=cls_id,
                        class_name=names.get(cls_id, "person"),
                        zone=self.zone_manager.zone_for_point(bbox, frame.shape),
                    )
                )

        return detections

    def process_frame(self, frame: np.ndarray) -> tuple[list[Detection], np.ndarray | None]:
        motion, mask = self.detect_motion(frame)
        if not motion:
            return [], mask

        return self.detect_persons(frame), mask

    def draw_detections(self, frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            label = f"INTRUDER {det.confidence:.0%}"
            if det.zone:
                label += f" [{det.zone}]"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), (0, 0, 255), -1)
            cv2.putText(
                frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )

        return frame
