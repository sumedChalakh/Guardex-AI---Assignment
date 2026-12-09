"""CLI entrypoint for headless processing, live display, and demo video recording."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Union

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration.calibrator import Calibrator
from src.pipeline.video_processor import VideoProcessor
from src.utils.logger import load_yaml_config, setup_logger
from src.utils.video_utils import VideoSource, create_video_writer

logger = setup_logger("guardex.main")


def run_pipeline(
    source: Union[int, str],
    settings_path: Path,
    calibration_path: Path,
    output_video: Optional[Path] = None,
    screenshot_dir: Optional[Path] = None,
    device: Optional[str] = None,
    belt_method: Optional[str] = None,
    parcel_fallback: bool = False,
    show_window: bool = False,
    max_frames: Optional[int] = None,
) -> dict:
    """Execute the full conveyor CV pipeline on a video file or camera stream."""
    settings = load_yaml_config(settings_path)
    if device is not None:
        settings.setdefault("system", {})["device"] = device
    if belt_method is not None:
        settings.setdefault("belt_speed", {})["method"] = belt_method
    if parcel_fallback:
        settings.setdefault("detection", {})["enable_parcel_fallback"] = True

    calibrator = Calibrator.from_yaml(calibration_path)
    proc_cfg = settings.get("processing", {})
    frame_w = int(proc_cfg.get("target_width", 960))
    frame_h = int(proc_cfg.get("target_height", 540))

    processor = VideoProcessor(
        settings=settings,
        calibrator=calibrator,
        frame_size=(frame_w, frame_h),
    )

    writer = None
    frames_processed = 0
    fps_sum = 0.0
    inf_sum = 0.0
    last_total_passed = 0

    if screenshot_dir is not None:
        screenshot_dir.mkdir(parents=True, exist_ok=True)

    with VideoSource(source, target_size=(frame_w, frame_h), use_threading=isinstance(source, int)) as cap:
        if not cap.is_opened:
            raise RuntimeError(cap.disconnect_reason or f"Failed to open source: {source}")

        if output_video is not None:
            writer = create_video_writer(output_video, fps=cap.source_fps, frame_size=(frame_w, frame_h))

        try:
            while True:
                pkt = cap.read()
                if pkt is None:
                    logger.info("Stream ended: %s", cap.disconnect_reason or "EOF")
                    break

                res = processor.process_frame(pkt.frame, pkt.frame_index, pkt.timestamp_sec)
                frames_processed += 1
                fps_sum += res.processing_fps
                inf_sum += res.inference_latency_ms
                last_total_passed = res.total_passed

                if writer is not None:
                    writer.write(res.annotated_frame)

                if screenshot_dir is not None and pkt.frame_index in {35, 95, 165}:
                    shot_path = screenshot_dir / f"demo_frame_{pkt.frame_index:04d}.png"
                    cv2.imwrite(str(shot_path), res.annotated_frame)

                if show_window:
                    cv2.imshow("Guardex AI Conveyor Monitor", res.annotated_frame)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break

                if max_frames is not None and frames_processed >= max_frames:
                    break
        finally:
            if writer is not None:
                writer.release()
            if show_window:
                cv2.destroyAllWindows()

    summary = {
        "source": str(source),
        "frames_processed": frames_processed,
        "total_passed": last_total_passed,
        "avg_fps": round(fps_sum / max(1, frames_processed), 2),
        "avg_inference_ms": round(inf_sum / max(1, frames_processed), 2),
        "device": processor.detector.device_info.device,
        "output_video": str(output_video) if output_video else None,
    }
    logger.info("Pipeline completed: %s", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Guardex AI Conveyor Belt Monitoring CLI")
    parser.add_argument(
        "--source",
        default=str(PROJECT_ROOT / "data" / "synthetic" / "scenario_1_normal.mp4"),
        help="Video file path or webcam index (e.g., 0).",
    )
    parser.add_argument("--settings", type=Path, default=PROJECT_ROOT / "config" / "settings.yaml")
    parser.add_argument("--calibration", type=Path, default=PROJECT_ROOT / "config" / "calibration.yaml")
    parser.add_argument("--output", type=Path, default=None, help="Optional output annotated MP4 path.")
    parser.add_argument("--screenshots", type=Path, default=None, help="Optional directory to save sample PNG frames.")
    parser.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"])
    parser.add_argument("--belt-method", default=None, choices=["lucas_kanade", "farneback", "marker"])
    parser.add_argument("--parcel-fallback", action="store_true", help="Enable fast MOG2 parcel fallback inside belt ROI.")
    parser.add_argument("--show", action="store_true", help="Display OpenCV preview window.")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    src: Union[int, str] = int(args.source) if str(args.source).isdigit() else args.source
    run_pipeline(
        source=src,
        settings_path=args.settings,
        calibration_path=args.calibration,
        output_video=args.output,
        screenshot_dir=args.screenshots,
        device=args.device,
        belt_method=args.belt_method,
        parcel_fallback=args.parcel_fallback,
        show_window=args.show,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
