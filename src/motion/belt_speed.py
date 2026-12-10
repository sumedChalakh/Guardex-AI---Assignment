"""Independent conveyor belt speed estimator using masked ROI optical flow."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from src.calibration.calibrator import Calibrator
from src.motion.optical_flow import (
    FlowMeasurement,
    estimate_farneback_flow,
    estimate_lucas_kanade_flow,
    estimate_marker_phase_flow,
)


@dataclass(frozen=True)
class BeltSpeedEstimate:
    """Output of independent conveyor belt speed estimation for one frame."""

    speed_px_per_sec: Optional[float]
    speed_mps: Optional[float]
    speed_mpm: Optional[float]
    velocity_vector_px_per_sec: Optional[Tuple[float, float]]
    is_calibrated: bool
    is_reliable: bool
    is_stopped: bool
    confidence: float
    status_reason: str
    method: str
    valid_points: int
    texture_variance: float
    roi_rect: Tuple[int, int, int, int]
    roi_polygon: Optional[Tuple[Tuple[int, int], ...]] = None


class BeltSpeedEstimator:
    """Estimates conveyor belt surface speed independently of tracked objects."""

    def __init__(
        self,
        roi_rect: Tuple[int, int, int, int],
        calibrator: Optional[Calibrator] = None,
        method: str = "lucas_kanade",
        bbox_exclusion_margin_px: int = 10,
        smoothing_alpha: float = 0.30,
        stop_threshold_px_per_sec: float = 4.0,
        belt_axis: Optional[Tuple[float, float]] = None,
        min_texture_variance: float = 10.0,
        max_flow_residual_px: float = 3.5,
        min_valid_points: int = 12,
        min_inlier_ratio: float = 0.45,
        lighting_change_threshold: float = 25.0,
        flow_scale: float = 0.5,
        unreliable_reset_seconds: float = 0.5,
        max_plausible_frame_shift_px: float = 45.0,
        roi_polygon: Optional[Sequence[Tuple[int, int]]] = None,
        lk_params: Optional[dict] = None,
        fb_params: Optional[dict] = None,
    ) -> None:
        self.roi_polygon: Optional[Tuple[Tuple[int, int], ...]] = None
        if roi_polygon is not None and len(roi_polygon) >= 3:
            pts = tuple((int(round(p[0])), int(round(p[1]))) for p in roi_polygon)
            arr = np.array(pts, dtype=np.int32)
            bx, by, bw, bh = cv2.boundingRect(arr)
            self.roi_rect = self._validate_roi((bx, by, bw, bh))
            self.roi_polygon = pts
        else:
            self.roi_rect = self._validate_roi(roi_rect)
        self.calibrator = calibrator or Calibrator.uncalibrated()
        self.method = method.lower().strip()
        if self.method not in {"lucas_kanade", "farneback", "marker"}:
            raise ValueError(f"Unsupported belt speed method: {method}")

        self.bbox_exclusion_margin_px = max(0, int(bbox_exclusion_margin_px))
        self.smoothing_alpha = min(1.0, max(0.01, float(smoothing_alpha)))
        self.stop_threshold_px_per_sec = max(0.0, float(stop_threshold_px_per_sec))
        self.min_texture_variance = float(min_texture_variance)
        self.max_flow_residual_px = float(max_flow_residual_px)
        self.min_valid_points = int(min_valid_points)
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.lighting_change_threshold = float(lighting_change_threshold)
        self.flow_scale = min(1.0, max(0.25, float(flow_scale)))
        self.unreliable_reset_seconds = max(0.05, float(unreliable_reset_seconds))
        self.max_plausible_frame_shift_px = max(5.0, float(max_plausible_frame_shift_px))

        if belt_axis is not None:
            ax, ay = float(belt_axis[0]), float(belt_axis[1])
            norm = math.hypot(ax, ay)
            self.belt_axis: Optional[Tuple[float, float]] = (ax / norm, ay / norm) if norm > 1e-6 else None
        else:
            self.belt_axis = None

        self.lk_params = lk_params or {}
        self.fb_params = fb_params or {}

        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._prev_scaled_gray: Optional[np.ndarray] = None
        self._prev_scaled_norm: Optional[np.ndarray] = None
        self._prev_scaled_mask: Optional[np.ndarray] = None
        self._prev_raw_texture_var: float = 0.0
        self._prev_timestamp_sec: Optional[float] = None
        self._smoothed_px_per_sec: Optional[float] = None
        self._smoothed_vec: Optional[Tuple[float, float]] = None
        self._unreliable_elapsed_sec: float = 0.0

    @staticmethod
    def _validate_roi(roi_rect: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        x, y, w, h = [int(v) for v in roi_rect]
        if w <= 16 or h <= 16:
            raise ValueError(f"Belt ROI width and height must exceed 16px, got {roi_rect}")
        return (max(0, x), max(0, y), w, h)

    @classmethod
    def from_normalized_roi(
        cls,
        roi_normalized: Sequence[float],
        frame_width: int,
        frame_height: int,
        **kwargs,
    ) -> "BeltSpeedEstimator":
        """Create BeltSpeedEstimator from normalized [x, y, w, h] coordinates."""
        if len(roi_normalized) != 4:
            raise ValueError("roi_normalized must contain 4 numbers: [x, y, w, h].")
        nx, ny, nw, nh = [float(v) for v in roi_normalized]
        rect = (
            int(round(nx * frame_width)),
            int(round(ny * frame_height)),
            int(round(nw * frame_width)),
            int(round(nh * frame_height)),
        )
        return cls(roi_rect=rect, **kwargs)

    @classmethod
    def from_normalized_polygon(
        cls,
        polygon_normalized: Sequence[Sequence[float]],
        frame_width: int,
        frame_height: int,
        **kwargs,
    ) -> "BeltSpeedEstimator":
        """Create BeltSpeedEstimator from normalized polygon vertices [(x, y), ...]."""
        if len(polygon_normalized) < 3:
            raise ValueError("polygon_normalized must contain at least 3 [x, y] points.")
        pts = [
            (int(round(float(p[0]) * frame_width)), int(round(float(p[1]) * frame_height)))
            for p in polygon_normalized
        ]
        bx, by, bw, bh = cv2.boundingRect(np.array(pts, dtype=np.int32))
        return cls(roi_rect=(bx, by, bw, bh), roi_polygon=pts, **kwargs)

    def set_calibrator(self, calibrator: Calibrator) -> None:
        self.calibrator = calibrator

    def update_roi(
        self,
        roi_rect: Tuple[int, int, int, int],
        roi_polygon: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> None:
        if roi_polygon is not None and len(roi_polygon) >= 3:
            pts = tuple((int(round(p[0])), int(round(p[1]))) for p in roi_polygon)
            bx, by, bw, bh = cv2.boundingRect(np.array(pts, dtype=np.int32))
            self.roi_rect = self._validate_roi((bx, by, bw, bh))
            self.roi_polygon = pts
        else:
            self.roi_rect = self._validate_roi(roi_rect)
            self.roi_polygon = None
        self.reset()

    def _clip_roi_to_frame(self, frame_shape: Tuple[int, ...]) -> Tuple[int, int, int, int]:
        fh, fw = frame_shape[:2]
        x, y, w, h = self.roi_rect
        x1 = max(0, min(x, fw - 1))
        y1 = max(0, min(y, fh - 1))
        x2 = max(x1 + 1, min(x + w, fw))
        y2 = max(y1 + 1, min(y + h, fh))
        return x1, y1, x2 - x1, y2 - y1

    def _build_belt_mask(
        self,
        roi: Tuple[int, int, int, int],
        object_bboxes: Sequence[Sequence[float]],
    ) -> np.ndarray:
        """Create binary mask inside ROI where 255 = exposed belt surface, 0 = excluded object/outside polygon."""
        rx, ry, rw, rh = roi
        if self.roi_polygon is not None:
            mask = np.zeros((rh, rw), dtype=np.uint8)
            shifted_poly = np.array([(px - rx, py - ry) for px, py in self.roi_polygon], dtype=np.int32)
            cv2.fillPoly(mask, [shifted_poly], 255)
        else:
            mask = np.full((rh, rw), 255, dtype=np.uint8)
        margin = self.bbox_exclusion_margin_px

        for bbox in object_bboxes:
            bx1, by1, bx2, by2 = [int(round(v)) for v in bbox[:4]]
            lx1 = max(0, bx1 - margin - rx)
            ly1 = max(0, by1 - margin - ry)
            lx2 = min(rw, bx2 + margin - rx)
            ly2 = min(rh, by2 + margin - ry)
            if lx2 > lx1 and ly2 > ly1:
                mask[ly1:ly2, lx1:lx2] = 0
        return mask

    def _prepare_scaled_roi(
        self,
        gray_roi: np.ndarray,
        mask_roi: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Downscale ROI & mask when large enough, apply cached CLAHE once, and measure raw texture variance."""
        h, w = gray_roi.shape[:2]
        # Measure texture variance on raw ROI (2x2 strided for speed) so downscale blur never alters thresholds
        raw_mask_sub = mask_roi[::2, ::2] > 0
        raw_var = float(np.var(gray_roi[::2, ::2][raw_mask_sub])) if np.any(raw_mask_sub) else 0.0

        if self.flow_scale < 0.99 and min(w, h) >= 64:
            sw = max(32, int(round(w * self.flow_scale)))
            sh = max(32, int(round(h * self.flow_scale)))
            applied_scale = sw / float(w)
            scaled_gray = cv2.resize(gray_roi, (sw, sh), interpolation=cv2.INTER_AREA)
            scaled_mask = cv2.resize(mask_roi, (sw, sh), interpolation=cv2.INTER_NEAREST)
        else:
            applied_scale = 1.0
            scaled_gray = gray_roi
            scaled_mask = mask_roi

        scaled_norm = self._clahe.apply(scaled_gray)
        return scaled_gray, scaled_norm, scaled_mask, applied_scale, raw_var

    def update(
        self,
        frame_bgr: np.ndarray,
        object_bboxes: Sequence[Sequence[float]],
        timestamp_sec: float,
    ) -> BeltSpeedEstimate:
        """Estimate independent belt speed for the current frame."""
        roi = self._clip_roi_to_frame(frame_bgr.shape)
        rx, ry, rw, rh = roi
        roi_bgr = frame_bgr[ry : ry + rh, rx : rx + rw]
        gray_roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.ndim == 3 else roi_bgr
        mask_roi = self._build_belt_mask(roi, object_bboxes)
        ts = float(timestamp_sec)

        scaled_gray, scaled_norm, scaled_mask, applied_scale, raw_var = self._prepare_scaled_roi(
            gray_roi, mask_roi
        )

        if self._prev_scaled_gray is None or self._prev_scaled_mask is None or self._prev_timestamp_sec is None:
            self._prev_scaled_gray = scaled_gray
            self._prev_scaled_norm = scaled_norm
            self._prev_scaled_mask = scaled_mask
            self._prev_raw_texture_var = raw_var
            self._prev_timestamp_sec = ts
            return BeltSpeedEstimate(
                speed_px_per_sec=None,
                speed_mps=None,
                speed_mpm=None,
                velocity_vector_px_per_sec=None,
                is_calibrated=self.calibrator.is_calibrated,
                is_reliable=False,
                is_stopped=False,
                confidence=0.0,
                status_reason="initializing",
                method=self.method,
                valid_points=0,
                texture_variance=round(raw_var, 2),
                roi_rect=roi,
                roi_polygon=self.roi_polygon,
            )

        dt = ts - self._prev_timestamp_sec
        if dt <= 1e-6 or self._prev_scaled_gray.shape != scaled_gray.shape:
            self._prev_scaled_gray = scaled_gray
            self._prev_scaled_norm = scaled_norm
            self._prev_scaled_mask = scaled_mask
            self._prev_raw_texture_var = raw_var
            self._prev_timestamp_sec = ts
            return BeltSpeedEstimate(
                speed_px_per_sec=None,
                speed_mps=None,
                speed_mpm=None,
                velocity_vector_px_per_sec=None,
                is_calibrated=self.calibrator.is_calibrated,
                is_reliable=False,
                is_stopped=False,
                confidence=0.0,
                status_reason="invalid_dt_or_shape",
                method=self.method,
                valid_points=0,
                texture_variance=0.0,
                roi_rect=roi,
                roi_polygon=self.roi_polygon,
            )

        flow_res = self._run_flow(
            self._prev_scaled_gray,
            scaled_gray,
            self._prev_scaled_mask,
            scaled_mask,
            prev_norm=self._prev_scaled_norm,
            curr_norm=scaled_norm,
            applied_scale=applied_scale,
            raw_texture_var=self._prev_raw_texture_var,
        )

        self._prev_scaled_gray = scaled_gray
        self._prev_scaled_norm = scaled_norm
        self._prev_scaled_mask = scaled_mask
        self._prev_raw_texture_var = raw_var
        self._prev_timestamp_sec = ts

        if not flow_res.is_reliable:
            self._unreliable_elapsed_sec += dt
            if self._unreliable_elapsed_sec >= self.unreliable_reset_seconds:
                self._smoothed_px_per_sec = None
                self._smoothed_vec = None
            return BeltSpeedEstimate(
                speed_px_per_sec=None,
                speed_mps=None,
                speed_mpm=None,
                velocity_vector_px_per_sec=None,
                is_calibrated=self.calibrator.is_calibrated,
                is_reliable=False,
                is_stopped=False,
                confidence=round(flow_res.inlier_ratio * 0.5, 3),
                status_reason=flow_res.reason,
                method=self.method,
                valid_points=flow_res.valid_points,
                texture_variance=round(flow_res.texture_variance, 2),
                roi_rect=roi,
                roi_polygon=self.roi_polygon,
            )

        inv_scale = 1.0 / applied_scale
        dx_orig = flow_res.dx_px * inv_scale
        dy_orig = flow_res.dy_px * inv_scale
        step_mag_px = math.hypot(dx_orig, dy_orig)

        # Reject scene cuts / sudden camera jumps instead of producing multi-m/s flow spikes
        if (
            step_mag_px > self.max_plausible_frame_shift_px
            or flow_res.lighting_delta > self.lighting_change_threshold * 1.5
        ):
            self._smoothed_px_per_sec = None
            self._smoothed_vec = None
            self._unreliable_elapsed_sec = 0.0
            return BeltSpeedEstimate(
                speed_px_per_sec=None,
                speed_mps=None,
                speed_mpm=None,
                velocity_vector_px_per_sec=None,
                is_calibrated=self.calibrator.is_calibrated,
                is_reliable=False,
                is_stopped=False,
                confidence=0.0,
                status_reason="scene_cut_or_camera_jump",
                method=self.method,
                valid_points=flow_res.valid_points,
                texture_variance=round(flow_res.texture_variance, 2),
                roi_rect=roi,
                roi_polygon=self.roi_polygon,
            )

        self._unreliable_elapsed_sec = 0.0
        vx = dx_orig / dt
        vy = dy_orig / dt

        if self.belt_axis is not None:
            raw_speed_px = abs(vx * self.belt_axis[0] + vy * self.belt_axis[1])
        else:
            raw_speed_px = math.hypot(vx, vy)

        if self._smoothed_px_per_sec is None:
            smoothed_px = raw_speed_px
            smoothed_vec = (vx, vy)
        else:
            alpha = self.smoothing_alpha
            smoothed_px = alpha * raw_speed_px + (1.0 - alpha) * self._smoothed_px_per_sec
            assert self._smoothed_vec is not None
            smoothed_vec = (
                alpha * vx + (1.0 - alpha) * self._smoothed_vec[0],
                alpha * vy + (1.0 - alpha) * self._smoothed_vec[1],
            )

        self._smoothed_px_per_sec = smoothed_px
        self._smoothed_vec = smoothed_vec

        is_stopped = smoothed_px < self.stop_threshold_px_per_sec
        reported_px = 0.0 if is_stopped else smoothed_px

        mps = self.calibrator.px_per_sec_to_mps(reported_px)
        mpm = self.calibrator.mps_to_mpm(mps) if mps is not None else None
        confidence = min(1.0, max(0.0, flow_res.inlier_ratio))

        return BeltSpeedEstimate(
            speed_px_per_sec=reported_px,
            speed_mps=mps,
            speed_mpm=mpm,
            velocity_vector_px_per_sec=smoothed_vec,
            is_calibrated=self.calibrator.is_calibrated,
            is_reliable=True,
            is_stopped=is_stopped,
            confidence=round(confidence, 3),
            status_reason="stopped" if is_stopped else "ok",
            method=self.method,
            valid_points=flow_res.valid_points,
            texture_variance=round(flow_res.texture_variance, 2),
            roi_rect=roi,
            roi_polygon=self.roi_polygon,
        )

    def _run_flow(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        prev_mask: np.ndarray,
        curr_mask: np.ndarray,
        prev_norm: Optional[np.ndarray],
        curr_norm: Optional[np.ndarray],
        applied_scale: float,
        raw_texture_var: float,
    ) -> FlowMeasurement:
        scaled_residual = max(1.5, self.max_flow_residual_px * applied_scale)

        if self.method == "lucas_kanade":
            raw_win = tuple(self.lk_params.get("win_size", (21, 21)))
            win_w = max(9, int(round(raw_win[0] * applied_scale)) | 1)
            win_h = max(9, int(round(raw_win[1] * applied_scale)) | 1)
            min_dist = max(4, int(round(float(self.lk_params.get("min_distance", 10)) * applied_scale)))
            blk_sz = max(7, int(round(float(self.lk_params.get("block_size", 15)) * applied_scale)) | 1)
            fb_err = max(1.0, 1.5 * applied_scale)
            return estimate_lucas_kanade_flow(
                prev_gray,
                curr_gray,
                prev_mask,
                curr_mask,
                max_corners=int(self.lk_params.get("max_corners", 180)),
                quality_level=float(self.lk_params.get("quality_level", 0.015)),
                min_distance=min_dist,
                block_size=blk_sz,
                win_size=(win_w, win_h),
                max_level=int(self.lk_params.get("max_level", 3)),
                min_valid_points=self.min_valid_points,
                min_inlier_ratio=self.min_inlier_ratio,
                max_flow_residual_px=scaled_residual,
                min_texture_variance=self.min_texture_variance,
                lighting_change_threshold=self.lighting_change_threshold,
                fb_max_error_px=fb_err,
                prev_norm_roi=prev_norm,
                curr_norm_roi=curr_norm,
                clahe=self._clahe,
                texture_variance_override=raw_texture_var,
            )
        if self.method == "farneback":
            raw_win = int(self.fb_params.get("winsize", 15))
            fb_win = max(7, int(round(raw_win * applied_scale)) | 1)
            step = max(2, int(round(float(self.fb_params.get("sample_step", 4)) * applied_scale)))
            return estimate_farneback_flow(
                prev_gray,
                curr_gray,
                prev_mask,
                curr_mask,
                pyr_scale=float(self.fb_params.get("pyr_scale", 0.5)),
                levels=int(self.fb_params.get("levels", 3)),
                winsize=fb_win,
                iterations=int(self.fb_params.get("iterations", 3)),
                poly_n=int(self.fb_params.get("poly_n", 5)),
                poly_sigma=float(self.fb_params.get("poly_sigma", 1.2)),
                sample_step=step,
                min_valid_points=self.min_valid_points,
                min_inlier_ratio=self.min_inlier_ratio,
                max_flow_residual_px=scaled_residual,
                min_texture_variance=self.min_texture_variance,
                lighting_change_threshold=self.lighting_change_threshold,
                prev_norm_roi=prev_norm,
                curr_norm_roi=curr_norm,
                clahe=self._clahe,
                texture_variance_override=raw_texture_var,
            )
        return estimate_marker_phase_flow(
            prev_gray,
            curr_gray,
            prev_mask,
            curr_mask,
            min_texture_variance=min(6.0, self.min_texture_variance),
            prev_norm_roi=prev_norm,
            curr_norm_roi=curr_norm,
            clahe=self._clahe,
            texture_variance_override=raw_texture_var,
        )

    def reset(self) -> None:
        self._prev_scaled_gray = None
        self._prev_scaled_norm = None
        self._prev_scaled_mask = None
        self._prev_raw_texture_var = 0.0
        self._prev_timestamp_sec = None
        self._smoothed_px_per_sec = None
        self._smoothed_vec = None
        self._unreliable_elapsed_sec = 0.0
