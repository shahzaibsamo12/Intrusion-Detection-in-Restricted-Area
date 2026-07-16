"""Alert handling: logging, snapshots, sound, and optional webhooks."""

from __future__ import annotations

import json
import logging
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from src.config import AlertsConfig
from src.detector import Detection


def _setup_logger(log_file: str) -> logging.Logger:
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("intrusion")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


class AlertManager:
    """Handles intrusion alerts with cooldown to prevent spam."""

    def __init__(self, config: AlertsConfig, cooldown_seconds: int = 10):
        self.config = config
        self.cooldown_seconds = cooldown_seconds
        self._last_alert_time: datetime | None = None
        self.logger = _setup_logger(config.log_file)

        if config.save_snapshots:
            Path(config.snapshot_dir).mkdir(parents=True, exist_ok=True)

    def _in_cooldown(self) -> bool:
        if self._last_alert_time is None:
            return False
        elapsed = (datetime.now(timezone.utc) - self._last_alert_time).total_seconds()
        return elapsed < self.cooldown_seconds

    def _play_alert_sound(self) -> None:
        if not self.config.sound:
            return
        try:
            import winsound

            winsound.Beep(1000, 500)
            winsound.Beep(1500, 500)
        except (ImportError, RuntimeError):
            print("\a", end="", flush=True)

    def _save_snapshot(self, frame: np.ndarray, detections: list[Detection]) -> Path | None:
        if not self.config.save_snapshots:
            return None

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"intrusion_{timestamp}.jpg"
        path = Path(self.config.snapshot_dir) / filename
        cv2.imwrite(str(path), frame)
        return path

    def _send_webhook(self, detections: list[Detection], snapshot_path: Path | None) -> None:
        if not self.config.webhook_url:
            return

        payload = {
            "event": "intrusion_detected",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "detection_count": len(detections),
            "detections": [
                {
                    "class": d.class_name,
                    "confidence": round(d.confidence, 3),
                    "bbox": d.bbox,
                    "zone": d.zone,
                }
                for d in detections
            ],
            "snapshot": str(snapshot_path) if snapshot_path else None,
        }

        req = urllib.request.Request(
            self.config.webhook_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=5) as response:
                self.logger.info("Webhook sent (status %s)", response.status)
        except urllib.error.URLError as exc:
            self.logger.warning("Webhook failed: %s", exc)

    def trigger(self, frame: np.ndarray, detections: list[Detection]) -> bool:
        """Trigger alert if not in cooldown. Returns True if alert was sent."""
        if not detections or self._in_cooldown():
            return False

        self._last_alert_time = datetime.now(timezone.utc)
        count = len(detections)
        zones = {d.zone for d in detections if d.zone}

        message = f"INTRUSION DETECTED — {count} person(s)"
        if zones:
            message += f" in zone(s): {', '.join(sorted(zones))}"

        self.logger.warning(message)
        self._play_alert_sound()
        snapshot_path = self._save_snapshot(frame, detections)
        if snapshot_path:
            self.logger.info("Snapshot saved: %s", snapshot_path)
        self._send_webhook(detections, snapshot_path)

        return True
