"""Lightweight edge-friendly foreground parcel detector for non-COCO conveyor cartons."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np

from src.detection.detector import Detection


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class ForegroundParcelDetector:
    """Fast CPU-only MOG2 foreground detector scoped to the belt ROI for unlabeled parcels/boxes."""

    def __init__(
        self,
        roi_rect: Tuple[int, int, int, int],
        min_area_px: int = 2000,
        max_area_fraction: float = 0.45,
        warmup_frames: int = 15,
        overlap_iou_thresh: float = 0.15,
    ) -> None:
        self.roi_rect = roi_rect
        self.min_area_px = max(200, int(min_area_px))
        self.max_area_fraction = float(max_area_fraction)
        self.warmup_frames = max(1, int(warmup_frames))
        self.overlap_iou_thresh = float(overlap_iou_thresh)

        self._mog = cv2.createBackgroundSubtractorMOG2(
            history=80, varThreshold=40, detectShadows=False
        )
        self._open_kernel = np.ones((5, 5), dtype=np.uint8)
        self._close_kernel = np.ones((15, 15), dtype=np.uint8)
        self._frames_seen = 0

    def update_roi(self, roi_rect: Tuple[int, int, int, int]) -> None:
        self.roi_rect = roi_rect
        self.reset()

    def reset(self) -> None:
        self._mog = cv2.createBackgroundSubtractorMOG2(
            history=80, varThreshold=40, detectShadows=False
        )
        self._frames_seen = 0

    def detect_supplemental(
        self,
        frame_bgr: np.ndarray,
        existing_detections: Sequence[Detection],
    ) -> List[Detection]:
        """Detect non-overlapping moving parcels inside the belt ROI."""
        fh, fw = frame_bgr.shape[:2]
        rx, ry, rw, rh = self.roi_rect
        x1 = max(0, min(rx, fw - 1))
        y1 = max(0, min(ry, fh - 1))
        x2 = max(x1 + 1, min(rx + rw, fw))
        y2 = max(y1 + 1, min(ry + rh, fh))

        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return []

        fg = self._mog.apply(crop)
        self._frames_seen += 1
        if self._frames_seen < self.warmup_frames:
            return []

        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._open_kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._close_kernel)

        roi_area = float((x2 - x1) * (y2 - y1))
        max_area = roi_area * self.max_area_fraction
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        supplemental: List[Detection] = []
        existing_boxes = [d.bbox for d in existing_detections]

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area_px or area > max_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 24 or bh < 24:
                continue
            cand = (float(x1 + bx), float(y1 + by), float(x1 + bx + bw), float(y1 + by + bh))
            if any(_box_iou(cand, eb) > self.overlap_iou_thresh for eb in existing_boxes):
                continue
            supplemental.append(
                Detection(
                    bbox=cand,
                    confidence=0.55,
                    class_id=-1,
                    class_name="parcel",
                )
            )
        return supplemental
