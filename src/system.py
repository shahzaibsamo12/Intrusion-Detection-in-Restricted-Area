"""Main anti-intrusion system orchestrator."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import cv2

from src.alerts import AlertManager
from src.config import Config
from src.detector import IntrusionDetector
from src.zones import ZoneManager


class AntiIntrusionSystem:
    """Coordinates camera feed, detection, alerts, and display."""

    def __init__(self, config: Config):
        self.config = config
        self.zone_manager = ZoneManager(config.zones.regions, config.zones.enabled)
        self.detector = IntrusionDetector(config.detection, self.zone_manager)
        self.alerts = AlertManager(
            config.alerts, cooldown_seconds=config.detection.cooldown_seconds
        )
        self._running = False
        self._frame_count = 0
        self._alert_count = 0

    def _open_camera(self) -> cv2.VideoCapture:
        source = self.config.camera.source
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        # DirectShow backend works more reliably on Windows webcams
        if isinstance(source, int):
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera source: {self.config.camera.source}")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera.height)
        cap.set(cv2.CAP_PROP_FPS, self.config.camera.fps)
        return cap

    def _draw_hud(self, frame, detections, fps: float) -> None:
        status = "ALERT" if detections else "MONITORING"
        color = (0, 0, 255) if detections else (0, 200, 0)

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (30, 30, 30), -1)
        cv2.putText(
            frame,
            f"Anti-Intrusion | {status} | FPS: {fps:.1f} | Alerts: {self._alert_count}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )
        cv2.putText(
            frame,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            (frame.shape[1] - 200, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
        )

    def run(self) -> None:
        cap = self._open_camera()
        self._running = True
        prev_time = time.perf_counter()

        print("Anti-Intrusion System started. Press 'q' to quit, 'z' to toggle zones overlay.")

        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to read frame. Exiting.")
                    break

                self._frame_count += 1
                detections, _ = self.detector.process_frame(frame)

                display = frame.copy()
                if self.config.display.draw_zones:
                    display = self.zone_manager.draw(display)
                if detections and self.config.display.draw_boxes:
                    display = self.detector.draw_detections(display, detections)

                if self.alerts.trigger(display, detections):
                    self._alert_count += 1

                now = time.perf_counter()
                fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now

                if self.config.display.show_feed:
                    self._draw_hud(display, detections, fps)
                    cv2.imshow("Anti-Intrusion System", display)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("z"):
                        self.config.display.draw_zones = not self.config.display.draw_zones

        finally:
            self._running = False
            cap.release()
            cv2.destroyAllWindows()
            print(f"System stopped. Processed {self._frame_count} frames, {self._alert_count} alerts.")

    def stop(self) -> None:
        self._running = False
