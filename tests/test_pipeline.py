"""Integration tests for VideoProcessor, VideoSource failure handling, and CPU fallback."""

from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest

from src.calibration.calibrator import Calibrator
from src.detection.detector import Detection
from src.detection.model_loader import DeviceInfo, resolve_device
from src.pipeline.video_processor import VideoProcessor
from src.utils.logger import load_yaml_config
from src.utils.video_utils import VideoSource


class _SyntheticMovingBoxDetector:
    """Deterministic detector stub used solely for isolated pipeline integration testing."""

    class_names = {0: "box"}
    device_info = DeviceInfo(
        device="cpu",
        requested="cpu",
        cuda_available=False,
        gpu_name=None,
        vram_gb=None,
        half_supported=False,
    )

    def __init__(self) -> None:
        self._step = 0

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        # Matches the moving white box drawn in the test loop below
        cx = 160.0 + self._step * 12.0
        self._step += 1
        return [
            Detection(
                bbox=(cx - 35.0, 230.0, cx + 35.0, 310.0),
                confidence=0.92,
                class_id=0,
                class_name="box",
            )
        ]


def test_video_processor_end_to_end_pipeline():
    settings = load_yaml_config("config/settings.yaml")
    settings["tracking"]["tracker_type"] = "custom_iou"
    settings["counting"]["line_normalized"] = [0.40, 0.15, 0.40, 0.85]  # x = 384 on 960px
    settings["belt_speed"]["roi_normalized"] = [0.05, 0.20, 0.90, 0.60]

    cal = Calibrator.from_manual(pixels_per_meter=300.0)
    processor = VideoProcessor(
        settings=settings,
        calibrator=cal,
        frame_size=(960, 540),
        detector=_SyntheticMovingBoxDetector(),
    )

    rng = np.random.default_rng(9)
    belt_base = rng.integers(50, 140, size=(540, 960, 3), dtype=np.uint8)
    for _ in range(500):
        cv2.circle(
            belt_base,
            (int(rng.integers(0, 960)), int(rng.integers(0, 540))),
            2,
            (225, 225, 225),
            -1,
        )

    last_res = None
    for i in range(30):
        # Belt moves 12px/frame at 25fps => 300 px/s => 1.0 m/s
        mat = np.float32([[1.0, 0.0, i * 12.0], [0.0, 1.0, 0.0]])
        frame = cv2.warpAffine(belt_base, mat, (960, 540), borderMode=cv2.BORDER_WRAP)
        cx = int(160 + i * 12)
        cv2.rectangle(frame, (cx - 35, 230), (cx + 35, 310), (40, 120, 220), -1)
        last_res = processor.process_frame(frame, frame_index=i, timestamp_sec=i * 0.04)

    assert last_res is not None
    assert last_res.total_passed == 1
    assert last_res.visible_count == 1
    assert last_res.avg_object_speed_mps == pytest.approx(1.0, abs=0.15)
    assert last_res.belt_speed.is_reliable is True
    assert last_res.belt_speed.speed_mps == pytest.approx(1.0, abs=0.18)
    assert last_res.annotated_frame.shape == (540, 960, 3)


def test_invalid_video_and_camera_failure_handling(tmp_path: Path):
    missing_path = tmp_path / "does_not_exist.mp4"
    src = VideoSource(missing_path)
    assert src.open() is False
    assert src.is_opened is False
    assert src.read() is None
    assert src.disconnect_reason is not None


def test_cpu_fallback_device_resolution():
    dev = resolve_device("cpu")
    assert dev.device == "cpu"
    assert dev.half_supported is False


def test_inference_stride_gt_one_is_disabled_regression():
    settings = load_yaml_config("config/settings.yaml")
    settings["detection"]["inference_stride"] = 4
    settings["tracking"]["tracker_type"] = "custom_iou"

    detector = _SyntheticMovingBoxDetector()
    cal = Calibrator.from_manual(pixels_per_meter=300.0)
    processor = VideoProcessor(
        settings=settings,
        calibrator=cal,
        frame_size=(960, 540),
        detector=detector,
    )

    assert processor.inference_stride == 1
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    for i in range(5):
        processor.process_frame(frame, frame_index=i, timestamp_sec=i * 0.04)

    # Verify detector ran on every single frame (no stale boxes reused)
    assert detector._step == 5


def test_foreground_parcel_fallback_detects_unlabeled_box():
    from src.detection.parcel_fallback import ForegroundParcelDetector

    det = ForegroundParcelDetector(roi_rect=(40, 40, 400, 200), min_area_px=900, warmup_frames=10)
    bg = np.full((280, 480, 3), (65, 68, 72), dtype=np.uint8)
    for i in range(12):
        assert det.detect_supplemental(bg, existing_detections=[]) == []

    # Place a moving unlabeled parcel inside the ROI
    fg_frame = bg.copy()
    cv2.rectangle(fg_frame, (180, 90), (260, 170), (160, 120, 75), -1)
    found = det.detect_supplemental(fg_frame, existing_detections=[])
    assert len(found) == 1
    assert found[0].class_name == "parcel"

    # When an existing YOLO detection overlaps, fallback suppresses duplicate
    suppressed = det.detect_supplemental(fg_frame, existing_detections=found)
    assert suppressed == []


def test_deduplicate_detections_and_belt_roi_filtering():
    from src.detection.detector import deduplicate_detections

    d_main = Detection(bbox=(200, 200, 320, 300), confidence=0.80, class_id=73, class_name="book")
    d_dup_cls = Detection(bbox=(205, 204, 315, 296), confidence=0.52, class_id=28, class_name="suitcase")
    d_nested = Detection(bbox=(220, 215, 280, 275), confidence=0.45, class_id=28, class_name="suitcase")
    d_off_belt = Detection(bbox=(50, 20, 140, 90), confidence=0.75, class_id=59, class_name="bed")

    deduped = deduplicate_detections([d_main, d_dup_cls, d_nested, d_off_belt], iou_threshold=0.55, containment_threshold=0.72)
    assert len(deduped) == 2
    assert deduped[0].class_name == "book"
    assert deduped[1].class_name == "bed"

    class _MixedDetector(_SyntheticMovingBoxDetector):
        def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
            return [d_main, d_off_belt]

    settings = load_yaml_config("config/settings.yaml")
    settings["tracking"]["tracker_type"] = "custom_iou"
    settings["tracking"]["min_track_hits"] = 1
    settings["detection"]["filter_to_belt_roi"] = True
    settings["belt_speed"]["roi_normalized"] = [0.15, 0.30, 0.70, 0.40]  # y: 162..378

    proc = VideoProcessor(
        settings=settings,
        calibrator=Calibrator.from_manual(pixels_per_meter=300.0),
        frame_size=(960, 540),
        detector=_MixedDetector(),
    )
    res = proc.process_frame(np.zeros((540, 960, 3), dtype=np.uint8), frame_index=0, timestamp_sec=0.0)
    assert len(res.detections) == 1
    assert res.detections[0].class_name == "book"
