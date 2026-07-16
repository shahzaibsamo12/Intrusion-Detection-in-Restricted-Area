"""Protected zone geometry and intrusion checks."""

from __future__ import annotations

import cv2
import numpy as np

from src.config import ZoneRegion


def _to_pixel_points(
    points: list[list[float]], width: int, height: int
) -> np.ndarray:
    pixel = np.array(
        [[int(x * width), int(y * height)] for x, y in points], dtype=np.int32
    )
    return pixel.reshape((-1, 1, 2))


class ZoneManager:
    """Manages protected regions and checks if detections fall inside them."""

    def __init__(self, regions: list[ZoneRegion], enabled: bool = False):
        self.regions = regions
        self.enabled = enabled

    def is_intrusion(self, bbox: tuple[int, int, int, int], frame_shape: tuple) -> bool:
        """Return True if bbox center is inside a protected zone (or all zones if disabled)."""
        if not self.enabled or not self.regions:
            return True

        height, width = frame_shape[:2]
        x1, y1, x2, y2 = bbox
        center = (int((x1 + x2) / 2), int((y1 + y2) / 2))

        for region in self.regions:
            polygon = _to_pixel_points(region.points, width, height)
            if cv2.pointPolygonTest(polygon, center, False) >= 0:
                return True

        return False

    def zone_for_point(
        self, bbox: tuple[int, int, int, int], frame_shape: tuple
    ) -> str | None:
        height, width = frame_shape[:2]
        x1, y1, x2, y2 = bbox
        center = (int((x1 + x2) / 2), int((y1 + y2) / 2))

        for region in self.regions:
            polygon = _to_pixel_points(region.points, width, height)
            if cv2.pointPolygonTest(polygon, center, False) >= 0:
                return region.name

        return None

    def draw(self, frame: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return frame

        height, width = frame.shape[:2]
        overlay = frame.copy()

        for region in self.regions:
            polygon = _to_pixel_points(region.points, width, height)
            cv2.fillPoly(overlay, [polygon], (0, 0, 255))
            cv2.polylines(frame, [polygon], True, (0, 0, 255), 2)
            cx = int(np.mean(polygon[:, 0, 0]))
            cy = int(np.mean(polygon[:, 0, 1]))
            cv2.putText(
                frame,
                region.name,
                (cx - 40, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        return cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)
