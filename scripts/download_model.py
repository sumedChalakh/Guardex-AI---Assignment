"""Download and verify the official lightweight YOLO nano model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.model_loader import load_yolo_model
from src.utils.logger import setup_logger

logger = setup_logger("guardex.download_model")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official YOLO nano weights into models/.")
    parser.add_argument("--model-name", default="yolo11n.pt")
    parser.add_argument("--model-path", type=Path, default=PROJECT_ROOT / "models" / "yolo11n.pt")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    model, dev_info = load_yolo_model(
        model_path=args.model_path,
        model_name=args.model_name,
        requested_device=args.device,
    )
    logger.info("Verified model %s on %s (%d classes)", args.model_path, dev_info.device, len(model.names))


if __name__ == "__main__":
    main()
