"""Configuration loader for the anti-intrusion system."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class CameraConfig:
    source: int | str = 0
    width: int = 1280
    height: int = 720
    fps: int = 30


@dataclass
class DetectionConfig:
    model: str = "yolov8n.pt"
    confidence: float = 0.5
    target_classes: list[int] = field(default_factory=lambda: [0])
    motion_threshold: int = 25
    min_motion_area: int = 1500
    cooldown_seconds: int = 10


@dataclass
class ZoneRegion:
    name: str
    points: list[list[float]]


@dataclass
class ZonesConfig:
    enabled: bool = False
    regions: list[ZoneRegion] = field(default_factory=list)


@dataclass
class AlertsConfig:
    sound: bool = True
    save_snapshots: bool = True
    snapshot_dir: str = "alerts"
    log_file: str = "logs/intrusion.log"
    webhook_url: str = ""


@dataclass
class DisplayConfig:
    show_feed: bool = True
    draw_boxes: bool = True
    draw_zones: bool = True


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    zones: ZonesConfig = field(default_factory=ZonesConfig)
    alerts: AlertsConfig = field(default_factory=AlertsConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)


def _build_config(data: dict[str, Any]) -> Config:
    zones_data = data.get("zones", {})
    regions = [
        ZoneRegion(name=r["name"], points=r["points"])
        for r in zones_data.get("regions", [])
    ]

    return Config(
        camera=CameraConfig(**data.get("camera", {})),
        detection=DetectionConfig(**data.get("detection", {})),
        zones=ZonesConfig(enabled=zones_data.get("enabled", False), regions=regions),
        alerts=AlertsConfig(**data.get("alerts", {})),
        display=DisplayConfig(**data.get("display", {})),
    )


def load_config(path: str | Path = "config.yaml") -> Config:
    config_path = Path(path)
    if not config_path.exists():
        return Config()

    with config_path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    return _build_config(data)
