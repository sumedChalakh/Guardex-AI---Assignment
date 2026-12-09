"""Optical flow and visual motion primitives for independent belt speed estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

_DEFAULT_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


@dataclass(frozen=True)
class FlowMeasurement:
    """Raw visual displacement statistics returned by an optical flow estimator."""

    dx_px: float
    dy_px: float
    valid_points: int
    total_points: int
    inlier_ratio: float
    residual_mad_px: float
    texture_variance: float
    lighting_delta: float
    method: str
    is_reliable: bool
    reason: str


def normalize_roi_illumination(
    prev_roi: np.ndarray,
    curr_roi: np.ndarray,
    mask: np.ndarray,
    clahe: Optional[cv2.CLAHE] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Align mean illumination inside the masked ROI and apply cached CLAHE."""
    valid_pixels = mask > 0
    if not np.any(valid_pixels):
        return prev_roi, curr_roi, 0.0

    prev_mean = float(np.mean(prev_roi[valid_pixels]))
    curr_mean = float(np.mean(curr_roi[valid_pixels]))
    lighting_delta = abs(curr_mean - prev_mean)

    if lighting_delta > 1.0:
        shifted = np.clip(curr_roi.astype(np.float32) + (prev_mean - curr_mean), 0, 255).astype(np.uint8)
    else:
        shifted = curr_roi

    active_clahe = clahe or _DEFAULT_CLAHE
    prev_eq = active_clahe.apply(prev_roi)
    curr_eq = active_clahe.apply(shifted)
    return prev_eq, curr_eq, lighting_delta


def _robust_vector_aggregate(
    vectors: np.ndarray,
    max_flow_residual_px: float,
    min_valid_points: int,
    min_inlier_ratio: float,
) -> Tuple[float, float, int, int, float, float, bool, str]:
    """Reject flow outliers using median + MAD filtering and compute dominant (dx, dy)."""
    total = int(len(vectors))
    if total < min_valid_points:
        return 0.0, 0.0, total, total, 0.0, 0.0, False, "insufficient_features"

    med_dx = float(np.median(vectors[:, 0]))
    med_dy = float(np.median(vectors[:, 1]))
    residuals = np.hypot(vectors[:, 0] - med_dx, vectors[:, 1] - med_dy)
    mad = float(np.median(residuals))
    threshold = max(float(max_flow_residual_px), 2.5 * mad + 0.5)

    inliers = vectors[residuals <= threshold]
    n_inliers = int(len(inliers))
    inlier_ratio = n_inliers / max(total, 1)

    if n_inliers < min_valid_points:
        return med_dx, med_dy, n_inliers, total, inlier_ratio, mad, False, "insufficient_inliers"
    if inlier_ratio < min_inlier_ratio:
        return med_dx, med_dy, n_inliers, total, inlier_ratio, mad, False, "low_inlier_ratio"

    dx = float(np.median(inliers[:, 0]))
    dy = float(np.median(inliers[:, 1]))
    return dx, dy, n_inliers, total, inlier_ratio, mad, True, "ok"


def estimate_lucas_kanade_flow(
    prev_gray_roi: np.ndarray,
    curr_gray_roi: np.ndarray,
    prev_mask_roi: np.ndarray,
    curr_mask_roi: np.ndarray,
    max_corners: int = 180,
    quality_level: float = 0.015,
    min_distance: int = 10,
    block_size: int = 15,
    win_size: Tuple[int, int] = (21, 21),
    max_level: int = 3,
    min_valid_points: int = 12,
    min_inlier_ratio: float = 0.45,
    max_flow_residual_px: float = 3.5,
    min_texture_variance: float = 18.0,
    lighting_change_threshold: float = 25.0,
    fb_max_error_px: float = 1.5,
    prev_norm_roi: Optional[np.ndarray] = None,
    curr_norm_roi: Optional[np.ndarray] = None,
    clahe: Optional[cv2.CLAHE] = None,
    texture_variance_override: Optional[float] = None,
) -> FlowMeasurement:
    """Estimate dominant belt displacement using forward-backward checked Lucas-Kanade optical flow."""
    combined_mask = cv2.bitwise_and(prev_mask_roi, curr_mask_roi)
    valid_area = combined_mask > 0
    if int(np.count_nonzero(valid_area)) < 48:
        return FlowMeasurement(0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, 0.0, "lucas_kanade", False, "roi_occluded")

    texture_var = (
        float(texture_variance_override)
        if texture_variance_override is not None
        else float(np.var(prev_gray_roi[valid_area]))
    )
    if texture_var < min_texture_variance:
        return FlowMeasurement(
            0.0, 0.0, 0, 0, 0.0, 0.0, texture_var, 0.0, "lucas_kanade", False, "low_surface_texture"
        )

    if prev_norm_roi is not None and curr_norm_roi is not None:
        prev_norm = prev_norm_roi
        curr_norm = curr_norm_roi
        lighting_delta = abs(float(np.mean(curr_gray_roi[valid_area])) - float(np.mean(prev_gray_roi[valid_area])))
    else:
        prev_norm, curr_norm, lighting_delta = normalize_roi_illumination(
            prev_gray_roi, curr_gray_roi, combined_mask, clahe=clahe
        )

    p0 = cv2.goodFeaturesToTrack(
        prev_norm,
        mask=prev_mask_roi,
        maxCorners=int(max_corners),
        qualityLevel=float(quality_level),
        minDistance=max(2, int(min_distance)),
        blockSize=max(3, int(block_size)),
    )

    if p0 is None or len(p0) < min_valid_points:
        n_pts = 0 if p0 is None else int(len(p0))
        return FlowMeasurement(
            0.0, 0.0, n_pts, n_pts, 0.0, 0.0, texture_var, lighting_delta, "lucas_kanade", False, "few_corners"
        )

    lk_params = dict(
        winSize=(max(5, int(win_size[0])), max(5, int(win_size[1]))),
        maxLevel=int(max_level),
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )

    p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_norm, curr_norm, p0, None, **lk_params)
    if p1 is None or st_fwd is None:
        return FlowMeasurement(
            0.0, 0.0, 0, len(p0), 0.0, 0.0, texture_var, lighting_delta, "lucas_kanade", False, "lk_failed"
        )

    p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_norm, prev_norm, p1, None, **lk_params)

    h, w = curr_mask_roi.shape[:2]
    vectors = []
    for i in range(len(p0)):
        if st_fwd[i][0] != 1 or st_bwd is None or st_bwd[i][0] != 1:
            continue
        x0, y0 = float(p0[i][0][0]), float(p0[i][0][1])
        x1, y1 = float(p1[i][0][0]), float(p1[i][0][1])
        xb, yb = float(p0_back[i][0][0]), float(p0_back[i][0][1])

        if float(np.hypot(x0 - xb, y0 - yb)) > fb_max_error_px:
            continue

        ix, iy = int(round(x1)), int(round(y1))
        if not (0 <= ix < w and 0 <= iy < h):
            continue
        if curr_mask_roi[iy, ix] == 0:
            continue

        vectors.append((x1 - x0, y1 - y0))

    vec_arr = np.asarray(vectors, dtype=np.float32) if vectors else np.empty((0, 2), dtype=np.float32)
    dx, dy, n_inliers, total, inlier_ratio, mad, ok, reason = _robust_vector_aggregate(
        vec_arr,
        max_flow_residual_px=max_flow_residual_px,
        min_valid_points=min_valid_points,
        min_inlier_ratio=min_inlier_ratio,
    )

    if not ok and lighting_delta > lighting_change_threshold:
        reason = "lighting_shock"

    return FlowMeasurement(
        dx_px=dx,
        dy_px=dy,
        valid_points=n_inliers,
        total_points=total,
        inlier_ratio=inlier_ratio,
        residual_mad_px=mad,
        texture_variance=texture_var,
        lighting_delta=lighting_delta,
        method="lucas_kanade",
        is_reliable=ok,
        reason=reason,
    )


def estimate_farneback_flow(
    prev_gray_roi: np.ndarray,
    curr_gray_roi: np.ndarray,
    prev_mask_roi: np.ndarray,
    curr_mask_roi: np.ndarray,
    pyr_scale: float = 0.5,
    levels: int = 3,
    winsize: int = 15,
    iterations: int = 3,
    poly_n: int = 5,
    poly_sigma: float = 1.2,
    sample_step: int = 4,
    min_valid_points: int = 20,
    min_inlier_ratio: float = 0.45,
    max_flow_residual_px: float = 3.5,
    min_texture_variance: float = 18.0,
    lighting_change_threshold: float = 25.0,
    prev_norm_roi: Optional[np.ndarray] = None,
    curr_norm_roi: Optional[np.ndarray] = None,
    clahe: Optional[cv2.CLAHE] = None,
    texture_variance_override: Optional[float] = None,
) -> FlowMeasurement:
    """Estimate dominant belt displacement using dense Farneback optical flow on masked ROI."""
    combined_mask = cv2.bitwise_and(prev_mask_roi, curr_mask_roi)
    valid_area = combined_mask > 0
    if int(np.count_nonzero(valid_area)) < 48:
        return FlowMeasurement(0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, 0.0, "farneback", False, "roi_occluded")

    texture_var = (
        float(texture_variance_override)
        if texture_variance_override is not None
        else float(np.var(prev_gray_roi[valid_area]))
    )
    if texture_var < min_texture_variance:
        return FlowMeasurement(
            0.0, 0.0, 0, 0, 0.0, 0.0, texture_var, 0.0, "farneback", False, "low_surface_texture"
        )

    if prev_norm_roi is not None and curr_norm_roi is not None:
        prev_norm = prev_norm_roi
        curr_norm = curr_norm_roi
        lighting_delta = abs(float(np.mean(curr_gray_roi[valid_area])) - float(np.mean(prev_gray_roi[valid_area])))
    else:
        prev_norm, curr_norm, lighting_delta = normalize_roi_illumination(
            prev_gray_roi, curr_gray_roi, combined_mask, clahe=clahe
        )

    flow = cv2.calcOpticalFlowFarneback(
        prev_norm,
        curr_norm,
        None,
        pyr_scale=float(pyr_scale),
        levels=int(levels),
        winsize=max(5, int(winsize)),
        iterations=int(iterations),
        poly_n=int(poly_n),
        poly_sigma=float(poly_sigma),
        flags=0,
    )

    step = max(1, int(sample_step))
    sampled_mask = combined_mask[::step, ::step] > 0
    sampled_flow = flow[::step, ::step][sampled_mask]

    dx, dy, n_inliers, total, inlier_ratio, mad, ok, reason = _robust_vector_aggregate(
        sampled_flow,
        max_flow_residual_px=max_flow_residual_px,
        min_valid_points=min_valid_points,
        min_inlier_ratio=min_inlier_ratio,
    )

    if not ok and lighting_delta > lighting_change_threshold:
        reason = "lighting_shock"

    return FlowMeasurement(
        dx_px=dx,
        dy_px=dy,
        valid_points=n_inliers,
        total_points=total,
        inlier_ratio=inlier_ratio,
        residual_mad_px=mad,
        texture_variance=texture_var,
        lighting_delta=lighting_delta,
        method="farneback",
        is_reliable=ok,
        reason=reason,
    )


def estimate_marker_phase_flow(
    prev_gray_roi: np.ndarray,
    curr_gray_roi: np.ndarray,
    prev_mask_roi: np.ndarray,
    curr_mask_roi: np.ndarray,
    min_texture_variance: float = 6.0,
    prev_norm_roi: Optional[np.ndarray] = None,
    curr_norm_roi: Optional[np.ndarray] = None,
    clahe: Optional[cv2.CLAHE] = None,
    texture_variance_override: Optional[float] = None,
) -> FlowMeasurement:
    """Marker / cleat phase-correlation motion estimator for low-texture belts with periodic markers."""
    combined_mask = cv2.bitwise_and(prev_mask_roi, curr_mask_roi)
    valid_area = combined_mask > 0
    if int(np.count_nonzero(valid_area)) < 48:
        return FlowMeasurement(0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, 0.0, "marker", False, "roi_occluded")

    texture_var = (
        float(texture_variance_override)
        if texture_variance_override is not None
        else float(np.var(prev_gray_roi[valid_area]))
    )
    if texture_var < min_texture_variance:
        return FlowMeasurement(
            0.0, 0.0, 0, 0, 0.0, 0.0, texture_var, 0.0, "marker", False, "no_visible_markers"
        )

    if prev_norm_roi is not None and curr_norm_roi is not None:
        prev_norm = prev_norm_roi
        curr_norm = curr_norm_roi
        lighting_delta = abs(float(np.mean(curr_gray_roi[valid_area])) - float(np.mean(prev_gray_roi[valid_area])))
    else:
        prev_norm, curr_norm, lighting_delta = normalize_roi_illumination(
            prev_gray_roi, curr_gray_roi, combined_mask, clahe=clahe
        )

    prev_f = prev_norm.astype(np.float32)
    curr_f = curr_norm.astype(np.float32)
    prev_fill = float(np.mean(prev_f[valid_area]))
    curr_fill = float(np.mean(curr_f[valid_area]))
    prev_f[~valid_area] = prev_fill
    curr_f[~valid_area] = curr_fill

    prev_f -= float(np.mean(prev_f))
    curr_f -= float(np.mean(curr_f))
    h, w = prev_f.shape
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    shift, response = cv2.phaseCorrelate(prev_f, curr_f, window=hann)
    dx, dy = float(shift[0]), float(shift[1])

    is_reliable = response >= 0.12
    reason = "ok" if is_reliable else "weak_marker_correlation"
    n_valid = int(np.count_nonzero(valid_area))

    return FlowMeasurement(
        dx_px=dx,
        dy_px=dy,
        valid_points=n_valid if is_reliable else 0,
        total_points=n_valid,
        inlier_ratio=float(min(1.0, max(0.0, response))),
        residual_mad_px=0.0,
        texture_variance=texture_var,
        lighting_delta=lighting_delta,
        method="marker",
        is_reliable=is_reliable,
        reason=reason,
    )
