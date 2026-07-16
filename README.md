# Anti-Intrusion System

A machine-learning-powered computer vision system that detects unauthorized persons using your webcam or IP camera feed. It combines motion detection with YOLOv8 person recognition for efficient, accurate intrusion alerts.

## Features

- **Two-stage detection** — motion pre-filter triggers YOLO inference only when activity is detected, saving CPU/GPU
- **Person detection** — uses YOLOv8 to identify humans with configurable confidence thresholds
- **Protected zones** — define normalized polygon regions; alerts fire only when a person enters a zone
- **Multi-channel alerts** — console logging, snapshot capture, system beep, optional webhook POST
- **Live HUD** — real-time status overlay with FPS, alert count, and bounding boxes
- **Flexible input** — webcam, video file, or RTSP stream

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

On first run, YOLOv8 will automatically download the model weights (`yolov8n.pt`, ~6 MB).

### 2. Run the system

```bash
python main.py
```

Press **q** to quit, **z** to toggle zone overlay.

### 3. Configure

Edit `config.yaml` to adjust camera source, detection sensitivity, zones, and alert settings.

## Usage Examples

```bash
# Default webcam
python main.py

# Specific camera index
python main.py --source 1

# Video file for testing
python main.py --source test_footage.mp4

# RTSP IP camera
python main.py --source "rtsp://user:pass@192.168.1.100/stream"

# Headless mode (no window, logs + snapshots only)
python main.py --no-display

# Custom config file
python main.py -c my_config.yaml
```

## Configuration Reference

| Section | Key | Description |
|---------|-----|-------------|
| `camera.source` | `0` | Webcam index, file path, or RTSP URL |
| `detection.confidence` | `0.5` | Minimum YOLO confidence (0–1) |
| `detection.motion_threshold` | `25` | Background subtraction sensitivity |
| `detection.cooldown_seconds` | `10` | Seconds between repeated alerts |
| `zones.enabled` | `false` | Restrict alerts to defined regions |
| `alerts.save_snapshots` | `true` | Save JPEG on each alert |
| `alerts.webhook_url` | `""` | POST JSON payload on intrusion |

### Defining Protected Zones

Set `zones.enabled: true` and define polygon regions with normalized coordinates (0.0–1.0):

```yaml
zones:
  enabled: true
  regions:
    - name: front_door
      points: [[0.2, 0.3], [0.8, 0.3], [0.8, 1.0], [0.2, 1.0]]
    - name: window
      points: [[0.0, 0.0], [0.3, 0.0], [0.3, 0.5], [0.0, 0.5]]
```

## Project Structure

```
Machine-Learning-Vision/
├── main.py              # Entry point
├── config.yaml          # Configuration
├── requirements.txt     # Dependencies
├── src/
│   ├── config.py        # Config loader
│   ├── detector.py      # Motion + YOLO detection
│   ├── zones.py         # Protected region geometry
│   ├── alerts.py        # Logging, snapshots, webhooks
│   └── system.py        # Main orchestrator
├── alerts/              # Saved intrusion snapshots (auto-created)
└── logs/                # Alert log files (auto-created)
```

## How It Works

```
Camera Feed
    │
    ▼
Motion Detection (background subtraction)
    │  no motion → skip frame
    ▼
YOLOv8 Person Detection
    │
    ▼
Zone Check (optional)
    │  outside zone → ignore
    ▼
Alert (log + snapshot + beep + webhook)
```

## Requirements

- Python 3.10+
- Webcam or compatible video source
- ~2 GB RAM (YOLOv8 nano model)
- GPU optional (CUDA accelerates inference)

## License

MIT
