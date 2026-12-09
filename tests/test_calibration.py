"""Unit tests for spatial calibration (src/calibration/calibrator.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.calibration.calibrator import CalibrationMode, Calibrator


def test_manual_calibration_variants():
    c1 = Calibrator.from_manual(pixels_per_meter=250.0)
    assert c1.is_calibrated is True
    assert c1.mode == CalibrationMode.MANUAL
    assert c1.pixels_to_meters(500.0) == pytest.approx(2.0)
    assert c1.px_per_sec_to_mps(125.0) == pytest.approx(0.5)
    assert c1.mps_to_mpm(0.5) == pytest.approx(30.0)

    c2 = Calibrator.from_manual(meters_per_pixel=0.004)
    assert c2.pixels_per_meter == pytest.approx(250.0)


def test_reference_calibration_and_yaml_roundtrip(tmp_path: Path):
    cal = Calibrator.from_reference((100.0, 200.0), (400.0, 600.0), known_distance_meters=2.0)
    # Distance = hypot(300, 400) = 500 px for 2.0 m => 250 px/m
    assert cal.pixels_per_meter == pytest.approx(250.0)
    assert cal.mode == CalibrationMode.REFERENCE

    yaml_path = tmp_path / "cal.yaml"
    cal.to_yaml(yaml_path)
    loaded = Calibrator.from_yaml(yaml_path)
    assert loaded.pixels_per_meter == pytest.approx(250.0)
    assert loaded.is_calibrated is True


def test_uncalibrated_returns_none():
    cal = Calibrator.uncalibrated()
    assert cal.is_calibrated is False
    assert cal.pixels_to_meters(100.0) is None
    assert cal.px_per_sec_to_mps(100.0) is None


def test_invalid_calibration_inputs_raise():
    with pytest.raises(ValueError):
        Calibrator.from_manual(pixels_per_meter=0.0)
    with pytest.raises(ValueError):
        Calibrator.from_manual(meters_per_pixel=-0.1)
    with pytest.raises(ValueError):
        Calibrator.from_reference((10.0, 10.0), (10.0, 10.0), known_distance_meters=1.0)
    with pytest.raises(ValueError):
        Calibrator.from_reference((0.0, 0.0), (100.0, 0.0), known_distance_meters=0.0)


def test_four_point_homography_calibration_and_yaml_roundtrip(tmp_path: Path):
    # Trapezoidal image ROI mapping to a 2.0m x 1.0m belt plane
    img_pts = [(120.0, 140.0), (820.0, 140.0), (900.0, 400.0), (40.0, 400.0)]
    wld_pts = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)]
    cal = Calibrator.from_homography(img_pts, wld_pts)

    assert cal.is_calibrated is True
    assert cal.is_homography is True
    assert cal.mode == CalibrationMode.HOMOGRAPHY

    # Top edge spans 2.0m, bottom edge spans 2.0m despite different pixel widths
    assert cal.pixel_points_to_meters((120.0, 140.0), (820.0, 140.0)) == pytest.approx(2.0, abs=1e-3)
    assert cal.pixel_points_to_meters((40.0, 400.0), (900.0, 400.0)) == pytest.approx(2.0, abs=1e-3)

    yaml_path = tmp_path / "homography_cal.yaml"
    cal.to_yaml(yaml_path)
    loaded = Calibrator.from_yaml(yaml_path)
    assert loaded.is_homography is True
    assert loaded.pixel_points_to_meters((40.0, 400.0), (900.0, 400.0)) == pytest.approx(2.0, abs=1e-3)
