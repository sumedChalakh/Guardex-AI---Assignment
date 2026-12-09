"""Unit tests for independent conveyor belt speed estimation (src/motion/belt_speed.py)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.calibration.calibrator import Calibrator
from src.motion.belt_speed import BeltSpeedEstimator


def _make_textured_belt_frames(
    num_frames: int = 12,
    shift_px_per_frame: float = 6.0,
    width: int = 400,
    height: int = 240,
    lighting_jump: bool = False,
) -> list[np.ndarray]:
    rng = np.random.default_rng(123)
    base = rng.integers(50, 150, size=(height, width, 3), dtype=np.uint8)
    # Add high-contrast speckles for strong Shi-Tomasi corners
    for _ in range(300):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        cv2.circle(base, (x, y), 2, (230, 230, 230), -1)

    frames = []
    for i in range(num_frames):
        mat = np.float32([[1.0, 0.0, i * shift_px_per_frame], [0.0, 1.0, 0.0]])
        warped = cv2.warpAffine(base, mat, (width, height), borderMode=cv2.BORDER_WRAP)
        if lighting_jump and i >= 6:
            warped = np.clip(warped.astype(np.int16) + 35, 0, 255).astype(np.uint8)
        frames.append(warped)
    return frames


@pytest.mark.parametrize("method", ["lucas_kanade", "farneback", "marker"])
def test_belt_speed_ignores_conflicting_object_motion(method: str):
    cal = Calibrator.from_manual(pixels_per_meter=200.0)  # 6 px/frame at 25fps = 150 px/s = 0.75 m/s
    est = BeltSpeedEstimator(
        roi_rect=(20, 20, 360, 200),
        calibrator=cal,
        method=method,
        bbox_exclusion_margin_px=6,
        smoothing_alpha=0.5,
    )

    frames = _make_textured_belt_frames(num_frames=10, shift_px_per_frame=6.0)
    dt = 0.04  # 25 FPS

    last = None
    for i, frame in enumerate(frames):
        # Paint a fast-moving bogus object moving OPPOSITE to the belt inside an excluded bbox
        ox1 = 260 - i * 15
        ox2 = ox1 + 80
        if ox1 > 20:
            cv2.rectangle(frame, (ox1, 70), (ox2, 160), (20, 200, 240), -1)
            bboxes = [(ox1, 70, ox2, 160)]
        else:
            bboxes = []
        last = est.update(frame, object_bboxes=bboxes, timestamp_sec=i * dt)

    assert last is not None
    assert last.is_reliable is True
    assert last.is_stopped is False
    assert last.speed_mps == pytest.approx(0.75, abs=0.12)


def test_belt_stopped_detection():
    cal = Calibrator.from_manual(pixels_per_meter=200.0)
    est = BeltSpeedEstimator(roi_rect=(20, 20, 360, 200), calibrator=cal, method="lucas_kanade")
    frames = _make_textured_belt_frames(num_frames=6, shift_px_per_frame=0.0)

    last = None
    for i, frame in enumerate(frames):
        last = est.update(frame, object_bboxes=[], timestamp_sec=i * 0.04)

    assert last is not None
    assert last.is_reliable is True
    assert last.is_stopped is True
    assert last.speed_mps == 0.0


def test_uniform_low_texture_belt_reports_unreliable():
    cal = Calibrator.from_manual(pixels_per_meter=200.0)
    est = BeltSpeedEstimator(roi_rect=(10, 10, 280, 180), calibrator=cal, method="lucas_kanade")

    uniform_frame = np.full((200, 300, 3), 120, dtype=np.uint8)
    est.update(uniform_frame, object_bboxes=[], timestamp_sec=0.0)
    res = est.update(uniform_frame, object_bboxes=[], timestamp_sec=0.04)

    assert res.is_reliable is False
    assert res.speed_mps is None
    assert res.speed_px_per_sec is None
    assert res.status_reason == "low_surface_texture"


def test_lighting_change_resilience():
    cal = Calibrator.from_manual(pixels_per_meter=200.0)
    est = BeltSpeedEstimator(roi_rect=(20, 20, 360, 200), calibrator=cal, method="lucas_kanade")
    frames = _make_textured_belt_frames(num_frames=10, shift_px_per_frame=5.0, lighting_jump=True)

    last = None
    for i, frame in enumerate(frames):
        last = est.update(frame, object_bboxes=[], timestamp_sec=i * 0.04)

    assert last is not None
    assert last.is_reliable is True
    assert last.speed_mps == pytest.approx(5.0 / 0.04 / 200.0, abs=0.12)


def test_angled_conveyor_movement_with_null_and_explicit_axis():
    cal = Calibrator.from_manual(pixels_per_meter=200.0)
    rng = np.random.default_rng(77)
    width, height = 400, 260
    base = rng.integers(50, 150, size=(height, width, 3), dtype=np.uint8)
    for _ in range(350):
        cv2.circle(base, (int(rng.integers(0, width)), int(rng.integers(0, height))), 2, (235, 235, 235), -1)

    dx_f, dy_f = 4.0, 3.0  # 5.0 px/frame diagonal -> at 25fps: 125 px/s -> 0.625 m/s
    frames = []
    for i in range(10):
        mat = np.float32([[1.0, 0.0, i * dx_f], [0.0, 1.0, i * dy_f]])
        frames.append(cv2.warpAffine(base, mat, (width, height), borderMode=cv2.BORDER_WRAP))

    est_mag = BeltSpeedEstimator(
        roi_rect=(20, 20, 360, 220),
        calibrator=cal,
        method="lucas_kanade",
        belt_axis=None,
        smoothing_alpha=0.5,
    )
    est_axis = BeltSpeedEstimator(
        roi_rect=(20, 20, 360, 220),
        calibrator=cal,
        method="lucas_kanade",
        belt_axis=(dx_f, dy_f),
        smoothing_alpha=0.5,
    )
    res_mag = res_axis = None
    for i, frame in enumerate(frames):
        res_mag = est_mag.update(frame, object_bboxes=[], timestamp_sec=i * 0.04)
        res_axis = est_axis.update(frame, object_bboxes=[], timestamp_sec=i * 0.04)

    assert res_mag is not None and res_mag.is_reliable is True
    assert res_mag.speed_mps == pytest.approx(0.625, abs=0.10)
    assert res_axis is not None and res_axis.is_reliable is True
    assert res_axis.speed_mps == pytest.approx(0.625, abs=0.10)


def test_prolonged_unreliable_resets_smoothed_belt_velocity():
    cal = Calibrator.from_manual(pixels_per_meter=200.0)
    est = BeltSpeedEstimator(
        roi_rect=(20, 20, 360, 200),
        calibrator=cal,
        method="lucas_kanade",
        unreliable_reset_seconds=0.3,
    )
    fast_frames = _make_textured_belt_frames(num_frames=6, shift_px_per_frame=8.0)
    for i, f in enumerate(fast_frames):
        est.update(f, object_bboxes=[], timestamp_sec=i * 0.04)
    assert est._smoothed_px_per_sec is not None

    uniform = np.full((200, 400, 3), 120, dtype=np.uint8)
    for j in range(10):
        res = est.update(uniform, object_bboxes=[], timestamp_sec=(6 + j) * 0.04)
        assert res.is_reliable is False
    assert est._smoothed_px_per_sec is None


def test_scene_cut_or_camera_jump_rejected():
    cal = Calibrator.from_manual(pixels_per_meter=200.0)
    est = BeltSpeedEstimator(
        roi_rect=(20, 20, 360, 200),
        calibrator=cal,
        method="lucas_kanade",
        max_plausible_frame_shift_px=40.0,
    )
    frames = _make_textured_belt_frames(num_frames=5, shift_px_per_frame=4.0)
    for i, f in enumerate(frames):
        est.update(f, object_bboxes=[], timestamp_sec=i * 0.04)

    # Inject a sudden scene cut with completely different brightness & texture
    cut_frame = np.full((240, 400, 3), 220, dtype=np.uint8)
    rng = np.random.default_rng(999)
    for _ in range(250):
        cv2.circle(cut_frame, (int(rng.integers(0, 400)), int(rng.integers(0, 240))), 3, (40, 40, 40), -1)

    res = est.update(cut_frame, object_bboxes=[], timestamp_sec=5 * 0.04)
    assert res.is_reliable is False
    assert res.speed_mps is None
    assert res.status_reason in {"scene_cut_or_camera_jump", "lighting_shock", "low_inlier_ratio", "insufficient_inliers"}
