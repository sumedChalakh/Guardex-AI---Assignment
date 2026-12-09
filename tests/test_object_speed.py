"""Unit tests for individual object speed estimation (src/motion/object_speed.py)."""

from __future__ import annotations

import pytest

from src.calibration.calibrator import Calibrator
from src.motion.object_speed import ObjectSpeedEstimator


def test_calibrated_constant_speed_with_variable_timestamps():
    cal = Calibrator.from_manual(pixels_per_meter=200.0)
    est = ObjectSpeedEstimator(
        calibrator=cal,
        history_window_seconds=0.8,
        min_samples=4,
        min_elapsed_seconds=0.15,
        smoothing_alpha=0.5,
    )

    # Object moves at true 0.50 m/s = 100 px/s with irregular frame intervals
    timestamps = [0.00, 0.03, 0.09, 0.14, 0.21, 0.30, 0.42]
    latest = None
    for t in timestamps:
        res = est.update([{"track_id": 1, "center": (100.0 + 100.0 * t, 200.0)}], timestamp_sec=t)
        latest = res[1]

    assert latest is not None
    assert latest.is_calibrated is True
    assert latest.is_stable is True
    assert latest.is_stopped is False
    assert latest.speed_mps == pytest.approx(0.50, abs=0.02)
    assert latest.speed_mpm == pytest.approx(30.0, abs=1.2)


def test_uncalibrated_does_not_fabricate_meters():
    est = ObjectSpeedEstimator(calibrator=Calibrator.uncalibrated(), min_samples=3, min_elapsed_seconds=0.1)
    for i in range(6):
        t = i * 0.05
        res = est.update([{"track_id": 2, "center": (50.0 + 150.0 * t, 100.0)}], timestamp_sec=t)

    sp = res[2]
    assert sp.is_calibrated is False
    assert sp.is_stable is True
    assert sp.speed_mps is None
    assert sp.speed_mpm is None
    assert sp.speed_px_per_sec == pytest.approx(150.0, abs=5.0)


def test_stopped_object_and_tracking_gap_recovery():
    cal = Calibrator.from_manual(pixels_per_meter=300.0)
    est = ObjectSpeedEstimator(
        calibrator=cal,
        min_samples=3,
        min_elapsed_seconds=0.1,
        max_gap_seconds=0.4,
        stop_speed_threshold_mps=0.03,
    )

    # Stopped object
    for i in range(6):
        res = est.update([{"track_id": 3, "center": (200.0, 200.0)}], timestamp_sec=i * 0.05)
    assert res[3].is_stable is True
    assert res[3].is_stopped is True
    assert res[3].speed_mps == 0.0

    # Long gap (> max_gap_seconds) resets history safely without huge spike or false zero
    res_after_gap = est.update([{"track_id": 3, "center": (320.0, 200.0)}], timestamp_sec=1.5)
    assert res_after_gap[3].is_stable is False
    assert res_after_gap[3].is_stopped is False


def test_rapid_stop_detection_after_motion():
    cal = Calibrator.from_manual(pixels_per_meter=250.0)
    est = ObjectSpeedEstimator(
        calibrator=cal,
        history_window_seconds=0.75,
        recent_window_seconds=0.28,
        min_samples=4,
        min_elapsed_seconds=0.12,
        stop_consecutive_frames=4,
    )

    dt = 0.04  # 25 fps
    # Move at 0.50 m/s = 125 px/s = 5 px/frame for 15 frames
    for i in range(15):
        res = est.update([{"track_id": 9, "center": (100.0 + i * 5.0, 200.0)}], timestamp_sec=i * dt)
    assert res[9].is_stable is True
    assert res[9].speed_mps == pytest.approx(0.50, abs=0.05)

    # Stop abruptly at x=170.0; verify stopped within 5 frames (0.20s)
    stopped_res = None
    for j in range(1, 6):
        stopped_res = est.update([{"track_id": 9, "center": (170.0, 200.0)}], timestamp_sec=(14 + j) * dt)

    assert stopped_res is not None
    assert stopped_res[9].is_stopped is True
    assert stopped_res[9].speed_mps == 0.0
