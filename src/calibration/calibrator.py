"""Spatial calibration module for converting pixel measurements to physical units."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.utils.logger import load_yaml_config, save_yaml_config


class CalibrationMode(str, Enum):
    UNCALIBRATED = "uncalibrated"
    MANUAL = "manual"
    REFERENCE = "reference"
    HOMOGRAPHY = "homography"


@dataclass
class CalibrationConfig:
    """Serializable spatial calibration configuration."""

    mode: CalibrationMode = CalibrationMode.MANUAL
    pixels_per_meter: float = 320.0
    reference_point_1: Tuple[float, float] = (200.0, 270.0)
    reference_point_2: Tuple[float, float] = (520.0, 270.0)
    known_distance_meters: float = 1.0
    homography_image_points: List[Tuple[float, float]] = field(default_factory=list)
    homography_world_points_m: List[Tuple[float, float]] = field(default_factory=list)
    camera_note: str = ""


class Calibrator:
    """Converts pixel distances and speeds into physical meters, m/s, and m/min."""

    def __init__(self, config: Optional[CalibrationConfig] = None) -> None:
        self.config = config or CalibrationConfig()
        self._pixels_per_meter: Optional[float] = None
        self._homography_inv: Optional[np.ndarray] = None
        self._recompute()

    def _recompute(self) -> None:
        mode = CalibrationMode(self.config.mode)
        self._homography_inv = None

        if mode == CalibrationMode.UNCALIBRATED:
            self._pixels_per_meter = None
            return

        if mode == CalibrationMode.MANUAL:
            ppm = float(self.config.pixels_per_meter)
            if ppm <= 0.0 or not math.isfinite(ppm):
                raise ValueError(f"pixels_per_meter must be positive and finite, got {ppm}")
            self._pixels_per_meter = ppm
            return

        if mode == CalibrationMode.REFERENCE:
            p1 = self.config.reference_point_1
            p2 = self.config.reference_point_2
            dist_m = float(self.config.known_distance_meters)
            if dist_m <= 0.0 or not math.isfinite(dist_m):
                raise ValueError(f"known_distance_meters must be positive, got {dist_m}")
            pixel_dist = math.hypot(float(p2[0]) - float(p1[0]), float(p2[1]) - float(p1[1]))
            if pixel_dist <= 1e-6:
                raise ValueError("Reference calibration points must not be identical.")
            self._pixels_per_meter = pixel_dist / dist_m
            return

        if mode == CalibrationMode.HOMOGRAPHY:
            img_pts = self.config.homography_image_points
            wld_pts = self.config.homography_world_points_m
            if len(img_pts) != 4 or len(wld_pts) != 4:
                raise ValueError("Homography calibration requires exactly 4 image points and 4 world points.")
            src = np.asarray(img_pts, dtype=np.float32)
            dst = np.asarray(wld_pts, dtype=np.float32)
            H = cv2.getPerspectiveTransform(src, dst)
            if abs(float(np.linalg.det(H))) < 1e-9 or not np.all(np.isfinite(H)):
                raise ValueError("Degenerate 4-point homography calibration points.")
            self._homography_inv = H
            # Compute approximate centerline scale (pixels/meter) for scalar fallback conversions
            img_span = math.hypot(float(src[1][0] - src[0][0]), float(src[1][1] - src[0][1]))
            wld_span = math.hypot(float(dst[1][0] - dst[0][0]), float(dst[1][1] - dst[0][1]))
            if wld_span <= 1e-6 or img_span <= 1e-6:
                raise ValueError("Homography points must span positive image and world distances.")
            self._pixels_per_meter = img_span / wld_span

    @classmethod
    def from_manual(
        cls,
        pixels_per_meter: Optional[float] = None,
        meters_per_pixel: Optional[float] = None,
        camera_note: str = "",
    ) -> "Calibrator":
        """Construct a manual calibrator from pixels_per_meter or meters_per_pixel."""
        if pixels_per_meter is not None and meters_per_pixel is not None:
            raise ValueError("Specify either pixels_per_meter or meters_per_pixel, not both.")
        if meters_per_pixel is not None:
            mpp = float(meters_per_pixel)
            if mpp <= 0.0 or not math.isfinite(mpp):
                raise ValueError(f"meters_per_pixel must be positive, got {mpp}")
            pixels_per_meter = 1.0 / mpp
        if pixels_per_meter is None:
            raise ValueError("Must provide pixels_per_meter or meters_per_pixel.")

        return cls(
            CalibrationConfig(
                mode=CalibrationMode.MANUAL,
                pixels_per_meter=float(pixels_per_meter),
                camera_note=camera_note,
            )
        )

    @classmethod
    def from_reference(
        cls,
        point_1: Tuple[float, float],
        point_2: Tuple[float, float],
        known_distance_meters: float,
        camera_note: str = "",
    ) -> "Calibrator":
        """Construct a calibrator from two image points separated by a known real-world distance."""
        return cls(
            CalibrationConfig(
                mode=CalibrationMode.REFERENCE,
                reference_point_1=(float(point_1[0]), float(point_1[1])),
                reference_point_2=(float(point_2[0]), float(point_2[1])),
                known_distance_meters=float(known_distance_meters),
                camera_note=camera_note,
            )
        )

    @classmethod
    def from_homography(
        cls,
        image_points: Sequence[Tuple[float, float]],
        world_points_meters: Sequence[Tuple[float, float]],
        camera_note: str = "",
    ) -> "Calibrator":
        """Construct a 4-point planar perspective calibrator mapping image pixels to world meters."""
        return cls(
            CalibrationConfig(
                mode=CalibrationMode.HOMOGRAPHY,
                homography_image_points=[(float(p[0]), float(p[1])) for p in image_points],
                homography_world_points_m=[(float(p[0]), float(p[1])) for p in world_points_meters],
                camera_note=camera_note,
            )
        )

    @classmethod
    def uncalibrated(cls) -> "Calibrator":
        """Construct an explicitly uncalibrated instance (reports pixel-only estimates)."""
        return cls(CalibrationConfig(mode=CalibrationMode.UNCALIBRATED))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Calibrator":
        """Load calibration settings from YAML."""
        raw = load_yaml_config(path)
        section = raw.get("calibration", raw)
        mode = CalibrationMode(str(section.get("mode", "uncalibrated")).lower())
        p1 = section.get("reference_point_1", [200.0, 270.0])
        p2 = section.get("reference_point_2", [520.0, 270.0])
        h_img = [(float(p[0]), float(p[1])) for p in section.get("homography_image_points", [])]
        h_wld = [(float(p[0]), float(p[1])) for p in section.get("homography_world_points_m", [])]
        cfg = CalibrationConfig(
            mode=mode,
            pixels_per_meter=float(section.get("pixels_per_meter", 320.0)),
            reference_point_1=(float(p1[0]), float(p1[1])),
            reference_point_2=(float(p2[0]), float(p2[1])),
            known_distance_meters=float(section.get("known_distance_meters", 1.0)),
            homography_image_points=h_img,
            homography_world_points_m=h_wld,
            camera_note=str(section.get("camera_note", "")),
        )
        return cls(cfg)

    def to_yaml(self, path: str | Path) -> None:
        """Persist calibration settings to YAML."""
        payload: Dict[str, Any] = {
            "calibration": {
                "mode": self.config.mode.value,
                "pixels_per_meter": round(float(self.pixels_per_meter or self.config.pixels_per_meter), 4),
                "reference_point_1": [float(self.config.reference_point_1[0]), float(self.config.reference_point_1[1])],
                "reference_point_2": [float(self.config.reference_point_2[0]), float(self.config.reference_point_2[1])],
                "known_distance_meters": float(self.config.known_distance_meters),
                "camera_note": self.config.camera_note,
            }
        }
        if self.config.homography_image_points and self.config.homography_world_points_m:
            payload["calibration"]["homography_image_points"] = [
                [float(p[0]), float(p[1])] for p in self.config.homography_image_points
            ]
            payload["calibration"]["homography_world_points_m"] = [
                [float(p[0]), float(p[1])] for p in self.config.homography_world_points_m
            ]
        save_yaml_config(path, payload)

    @property
    def mode(self) -> CalibrationMode:
        return self.config.mode

    @property
    def is_calibrated(self) -> bool:
        return self._pixels_per_meter is not None and self._pixels_per_meter > 0.0

    @property
    def is_homography(self) -> bool:
        return self._homography_inv is not None

    @property
    def pixels_per_meter(self) -> Optional[float]:
        return self._pixels_per_meter

    @property
    def meters_per_pixel(self) -> Optional[float]:
        if self._pixels_per_meter is None or self._pixels_per_meter <= 0.0:
            return None
        return 1.0 / self._pixels_per_meter

    def image_to_world_meters(self, point_px: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        """Project an image point (x, y) into planar world coordinates (X_m, Y_m) when homography is active."""
        if self._homography_inv is None:
            return None
        pts = np.array([[[float(point_px[0]), float(point_px[1])]]], dtype=np.float32)
        warped = cv2.perspectiveTransform(pts, self._homography_inv)[0][0]
        return (float(warped[0]), float(warped[1]))

    def pixel_points_to_meters(
        self,
        point_1_px: Tuple[float, float],
        point_2_px: Tuple[float, float],
    ) -> Optional[float]:
        """Compute physical distance between two image points (uses homography if active, else scalar scale)."""
        if not self.is_calibrated:
            return None
        if self._homography_inv is not None:
            w1 = self.image_to_world_meters(point_1_px)
            w2 = self.image_to_world_meters(point_2_px)
            if w1 is not None and w2 is not None:
                return math.hypot(w2[0] - w1[0], w2[1] - w1[1])
        px_dist = math.hypot(float(point_2_px[0]) - float(point_1_px[0]), float(point_2_px[1]) - float(point_1_px[1]))
        return self.pixels_to_meters(px_dist)

    def pixels_to_meters(self, pixels: float) -> Optional[float]:
        """Convert a scalar pixel distance to meters. Returns None if uncalibrated."""
        if not self.is_calibrated or self._pixels_per_meter is None:
            return None
        return float(pixels) / self._pixels_per_meter

    def px_per_sec_to_mps(self, px_per_sec: float) -> Optional[float]:
        """Convert pixel speed (px/s) to meters per second. Returns None if uncalibrated."""
        return self.pixels_to_meters(px_per_sec)

    @staticmethod
    def mps_to_mpm(mps: float) -> float:
        """Convert meters per second to meters per minute."""
        return float(mps) * 60.0

    def describe(self) -> str:
        """Human-readable calibration status string."""
        if not self.is_calibrated:
            return "Uncalibrated (pixel measurements only)"
        if self.mode == CalibrationMode.HOMOGRAPHY:
            return f"Calibrated (homography): 4-point planar transform (~{self._pixels_per_meter:.1f} px/m ref)"
        return (
            f"Calibrated ({self.mode.value}): "
            f"{self._pixels_per_meter:.2f} px/m "
            f"({self.meters_per_pixel:.5f} m/px)"
        )
