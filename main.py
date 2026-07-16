#!/usr/bin/env python3
"""Entry point for the Anti-Intrusion System."""

import argparse
import sys
from pathlib import Path

# Ensure project root is on path when run directly
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import load_config
from src.system import AntiIntrusionSystem


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Anti-Intrusion System — detect unauthorized persons via webcam"
    )
    parser.add_argument(
        "-c", "--config",
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)",
    )
    parser.add_argument(
        "--source",
        help="Override camera source (0, file path, or RTSP URL)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without showing video feed",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    if args.source is not None:
        config.camera.source = int(args.source) if args.source.isdigit() else args.source
    if args.no_display:
        config.display.show_feed = False

    system = AntiIntrusionSystem(config)
    system.run()


if __name__ == "__main__":
    main()
