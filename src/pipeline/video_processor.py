"""End-to-end real-time video processing pipeline combining detection, tracking, counting, and speed."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.calibration.calibrator import Calibrator
from src.counting.object_counter import CountingEvent, ObjectCounter
from src.detection.detector import Detection, ObjectDetector
from src.detection.parcel_fallback import ForegroundParcelDetector
from src.motion.belt_speed import BeltSpeedEstimate, BeltSpeedEstimator
from src.motion.object_speed import ObjectSpeedEstimate, ObjectSpeedEstimator
from src.tracking.object_tracker import ObjectTracker, TrackedObject
from src.utils.logger import load_yaml_config, setup_logger

logger = setup_logger("guardex.pipeline")


@dataclass
class FrameResult:
    """Complete per-frame output produced by VideoProcessor."""

    frame_index: int
    timestamp_sec: float
    annotated_frame: np.ndarray
    detections: List[Detection]
    tracks: List[TrackedObject]
    object_speeds: Dict[int, ObjectSpeedEstimate]
    belt_speed: BeltSpeedEstimate
    new_counting_events: List[CountingEvent]
    total_passed: int
    forward_count: int
    reverse_count: int
    visible_count: int
    avg_object_speed_mps: Optional[float]
    avg_object_speed_px_per_sec: float
    avg_confidence: float
    processing_fps: float
    inference_latency_ms: float
    total_latency_ms: float
    device: str


class VideoProcessor:
    """Modular conveyor monitoring pipeline."""

    def __init__(
        self,
        settings: Dict[str, Any],
        calibrator: Calibrator,
        frame_size: Tuple[int, int] = (960, 540),
        detector: Optional[Any] = None,
    ) -> None:
        self.settings = settings
        self.calibrator = calibrator
        self.frame_width, self.frame_height = int(frame_size[0]), int(frame_size[1])

        sys_cfg = settings.get("system", {})
        det_cfg = settings.get("detection", {})
        trk_cfg = settings.get("tracking", {})
        cnt_cfg = settings.get("counting", {})
        obj_spd_cfg = settings.get("object_speed", {})
        belt_cfg = settings.get("belt_speed", {})
        proc_cfg = settings.get("processing", {})

        if detector is not None:
            self.detector = detector
        else:
            self.detector = ObjectDetector(
                model_path=str(det_cfg.get("model_path", "models/yolo11n.pt")),
                model_name=str(det_cfg.get("model_name", "yolo11n.pt")),
                device=str(sys_cfg.get("device", "auto")),
                confidence_threshold=float(det_cfg.get("confidence_threshold", 0.25)),
                iou_threshold=float(det_cfg.get("iou_threshold", 0.45)),
                input_resolution=det_cfg.get("input_resolution", [640, 640]),
                target_classes=det_cfg.get("target_classes", []),
                excluded_classes=det_cfg.get("excluded_classes", ["person"]),
                max_detections=int(det_cfg.get("max_detections", 50)),
                half_precision=bool(det_cfg.get("half_precision", True)),
                agnostic_nms_iou=float(det_cfg.get("agnostic_nms_iou", 0.55)),
                containment_thresh=float(det_cfg.get("containment_thresh", 0.72)),
            )

        self.filter_to_belt_roi = bool(det_cfg.get("filter_to_belt_roi", True))
        self.belt_roi_filter_margin_px = float(det_cfg.get("belt_roi_filter_margin_px", 22.0))

        requested_stride = int(det_cfg.get("inference_stride", 1))
        if requested_stride != 1:
            logger.warning(
                "inference_stride=%d requested, but values > 1 are disabled to prevent stale bounding boxes "
                "from corrupting object speed timestamps and belt exclusion masks. Enforcing inference_stride=1.",
                requested_stride,
            )
        self.inference_stride = 1
        self.draw_overlays = bool(proc_cfg.get("draw_overlays", True))

        class_names = {-1: "parcel", **dict(getattr(self.detector, "class_names", {}))}
        self.tracker = ObjectTracker(
            tracker_type=str(trk_cfg.get("tracker_type", "bytetrack")),
            track_high_thresh=float(trk_cfg.get("track_high_thresh", 0.25)),
            track_low_thresh=float(trk_cfg.get("track_low_thresh", 0.1)),
            new_track_thresh=float(trk_cfg.get("new_track_thresh", 0.25)),
            track_buffer=int(trk_cfg.get("track_buffer", 30)),
            match_thresh=float(trk_cfg.get("match_thresh", 0.8)),
            min_track_hits=int(trk_cfg.get("min_track_hits", 2)),
            class_names=class_names,
        )

        self.counter = ObjectCounter.from_normalized_line(
            line_normalized=cnt_cfg.get("line_normalized", [0.52, 0.18, 0.52, 0.86]),
            frame_width=self.frame_width,
            frame_height=self.frame_height,
            direction=str(cnt_cfg.get("direction", "both")),
            hysteresis_pixels=float(cnt_cfg.get("hysteresis_pixels", 12.0)),
            min_frames_between_crossings=int(cnt_cfg.get("min_frames_between_crossings", 10)),
            require_confirmed_track=bool(cnt_cfg.get("require_confirmed_track", True)),
        )

        self.object_speed_estimator = ObjectSpeedEstimator(
            calibrator=self.calibrator,
            history_window_seconds=float(obj_spd_cfg.get("history_window_seconds", 0.75)),
            recent_window_seconds=float(obj_spd_cfg.get("recent_window_seconds", 0.28)),
            min_samples=int(obj_spd_cfg.get("min_samples", 4)),
            min_elapsed_seconds=float(obj_spd_cfg.get("min_elapsed_seconds", 0.12)),
            smoothing_alpha=float(obj_spd_cfg.get("smoothing_alpha", 0.35)),
            stop_speed_threshold_mps=float(obj_spd_cfg.get("stop_speed_threshold_mps", 0.03)),
            stop_consecutive_frames=int(obj_spd_cfg.get("stop_consecutive_frames", 4)),
            stop_step_px_threshold=float(obj_spd_cfg.get("stop_step_px_threshold", 1.6)),
            max_gap_seconds=float(obj_spd_cfg.get("max_gap_seconds", 0.5)),
            max_plausible_mps=float(obj_spd_cfg.get("max_plausible_mps", 15.0)),
        )

        belt_axis_raw = belt_cfg.get("belt_axis", None)
        belt_axis = (float(belt_axis_raw[0]), float(belt_axis_raw[1])) if belt_axis_raw else None
        belt_common_kwargs = dict(
            frame_width=self.frame_width,
            frame_height=self.frame_height,
            calibrator=self.calibrator,
            method=str(belt_cfg.get("method", "lucas_kanade")),
            bbox_exclusion_margin_px=int(belt_cfg.get("bbox_exclusion_margin_px", 10)),
            smoothing_alpha=float(belt_cfg.get("smoothing_alpha", 0.30)),
            stop_threshold_px_per_sec=float(belt_cfg.get("stop_threshold_px_per_sec", 4.0)),
            belt_axis=belt_axis,
            min_texture_variance=float(belt_cfg.get("min_texture_variance", 10.0)),
            max_flow_residual_px=float(belt_cfg.get("max_flow_residual_px", 3.5)),
            min_valid_points=int(belt_cfg.get("min_valid_points", 12)),
            min_inlier_ratio=float(belt_cfg.get("min_inlier_ratio", 0.45)),
            lighting_change_threshold=float(belt_cfg.get("lighting_change_threshold", 25.0)),
            flow_scale=float(belt_cfg.get("flow_scale", 0.5)),
            unreliable_reset_seconds=float(belt_cfg.get("unreliable_reset_seconds", 0.5)),
            max_plausible_frame_shift_px=float(belt_cfg.get("max_plausible_frame_shift_px", 45.0)),
            lk_params={
                "max_corners": belt_cfg.get("lk_max_corners", 180),
                "quality_level": belt_cfg.get("lk_quality_level", 0.008),
                "min_distance": belt_cfg.get("lk_min_distance", 10),
                "block_size": belt_cfg.get("lk_block_size", 15),
                "win_size": belt_cfg.get("lk_win_size", [21, 21]),
                "max_level": belt_cfg.get("lk_max_level", 3),
            },
            fb_params={
                "pyr_scale": belt_cfg.get("fb_pyr_scale", 0.5),
                "levels": belt_cfg.get("fb_levels", 3),
                "winsize": belt_cfg.get("fb_winsize", 15),
                "iterations": belt_cfg.get("fb_iterations", 3),
                "poly_n": belt_cfg.get("fb_poly_n", 5),
                "poly_sigma": belt_cfg.get("fb_poly_sigma", 1.2),
                "sample_step": belt_cfg.get("fb_sample_step", 4),
            },
        )
        poly_norm = belt_cfg.get("roi_polygon_normalized")
        if poly_norm and len(poly_norm) >= 3:
            self.belt_speed_estimator = BeltSpeedEstimator.from_normalized_polygon(
                polygon_normalized=poly_norm,
                **belt_common_kwargs,
            )
        else:
            self.belt_speed_estimator = BeltSpeedEstimator.from_normalized_roi(
                roi_normalized=belt_cfg.get("roi_normalized", [0.10, 0.24, 0.80, 0.52]),
                **belt_common_kwargs,
            )

        self.enable_parcel_fallback = bool(det_cfg.get("enable_parcel_fallback", False))
        self.parcel_detector: Optional[ForegroundParcelDetector] = (
            ForegroundParcelDetector(roi_rect=self.belt_speed_estimator.roi_rect)
            if self.enable_parcel_fallback
            else None
        )

        fps_win = max(5, int(proc_cfg.get("fps_window_size", 30)))
        self._frame_times: Deque[float] = deque(maxlen=fps_win)
        self._last_detections: List[Detection] = []
        self._last_tracks: List[TrackedObject] = []
        self._last_inference_ms: float = 0.0
        self._total_detected_instances: int = 0

    @classmethod
    def from_config_files(
        cls,
        settings_path: str | Path = "config/settings.yaml",
        calibration_path: str | Path = "config/calibration.yaml",
        frame_size: Optional[Tuple[int, int]] = None,
        detector: Optional[Any] = None,
    ) -> "VideoProcessor":
        settings = load_yaml_config(settings_path)
        calibrator = Calibrator.from_yaml(calibration_path)
        proc = settings.get("processing", {})
        resolved_size = frame_size or (
            int(proc.get("target_width", 960)),
            int(proc.get("target_height", 540)),
        )
        return cls(
            settings=settings,
            calibrator=calibrator,
            frame_size=resolved_size,
            detector=detector,
        )

    def set_calibrator(self, calibrator: Calibrator) -> None:
        self.calibrator = calibrator
        self.object_speed_estimator.set_calibrator(calibrator)
        self.belt_speed_estimator.set_calibrator(calibrator)

    def update_counting_line_normalized(self, line_norm: Sequence[float]) -> None:
        x1, y1, x2, y2 = [float(v) for v in line_norm]
        self.counter.update_line(
            (x1 * self.frame_width, y1 * self.frame_height),
            (x2 * self.frame_width, y2 * self.frame_height),
        )

    def update_belt_roi_normalized(self, roi_norm: Sequence[float]) -> None:
        nx, ny, nw, nh = [float(v) for v in roi_norm]
        rect = (
            int(round(nx * self.frame_width)),
            int(round(ny * self.frame_height)),
            int(round(nw * self.frame_width)),
            int(round(nh * self.frame_height)),
        )
        self.belt_speed_estimator.update_roi(rect)
        if self.parcel_detector is not None:
            self.parcel_detector.update_roi(rect)

    def reset_state(self) -> None:
        self.tracker.reset()
        self.counter.reset()
        self.object_speed_estimator.reset()
        self.belt_speed_estimator.reset()
        if self.parcel_detector is not None:
            self.parcel_detector.reset()
        self._frame_times.clear()
        self._last_detections = []
        self._last_tracks = []
        self._last_inference_ms = 0.0
        self._total_detected_instances = 0

    def _filter_detections_to_belt(self, detections: Sequence[Detection]) -> List[Detection]:
        """Keep only detections whose centers lie within the configured conveyor belt ROI."""
        if not self.filter_to_belt_roi or not detections:
            return list(detections)

        m = self.belt_roi_filter_margin_px
        poly = self.belt_speed_estimator.roi_polygon
        if poly is not None:
            poly_arr = np.array(poly, dtype=np.int32)
            return [
                d
                for d in detections
                if cv2.pointPolygonTest(poly_arr, (float(d.center[0]), float(d.center[1])), True) >= -m
            ]

        rx, ry, rw, rh = self.belt_speed_estimator.roi_rect
        return [
            d
            for d in detections
            if (rx - m) <= d.center[0] <= (rx + rw + m) and (ry - m) <= d.center[1] <= (ry + rh + m)
        ]

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
    ) -> FrameResult:
        """Process a single BGR frame through detection, tracking, counting, and speed modules."""
        t_start = time.perf_counter()

        # Resize if incoming frame differs from configured processing resolution
        fh, fw = frame_bgr.shape[:2]
        if fw != self.frame_width or fh != self.frame_height:
            frame = cv2.resize(frame_bgr, (self.frame_width, self.frame_height), interpolation=cv2.INTER_AREA)
        else:
            frame = frame_bgr

        t_inf_start = time.perf_counter()
        detections = self.detector.detect(frame)
        detections = self._filter_detections_to_belt(detections)
        if self.parcel_detector is not None:
            detections = list(detections) + self.parcel_detector.detect_supplemental(frame, detections)
        self._last_inference_ms = (time.perf_counter() - t_inf_start) * 1000.0
        self._last_detections = detections
        self._total_detected_instances += len(detections)
        tracks = self.tracker.update(detections, frame_bgr=frame)
        self._last_tracks = tracks

        track_dicts = [t.to_dict() for t in tracks]
        new_events = self.counter.update(track_dicts, frame_index=frame_index, timestamp_sec=timestamp_sec)
        object_speeds = self.object_speed_estimator.update(track_dicts, timestamp_sec=timestamp_sec)

        # Exclude both tracked and raw detected object boxes from belt optical flow ROI
        exclusion_boxes: List[Tuple[float, float, float, float]] = [t.bbox for t in tracks]
        for d in detections:
            exclusion_boxes.append(d.bbox)
        belt_speed = self.belt_speed_estimator.update(frame, exclusion_boxes, timestamp_sec=timestamp_sec)

        stable_mps = [
            est.speed_mps
            for est in object_speeds.values()
            if est.is_stable and est.speed_mps is not None
        ]
        stable_px = [
            est.speed_px_per_sec
            for est in object_speeds.values()
            if est.is_stable
        ]
        avg_obj_mps = float(np.mean(stable_mps)) if stable_mps else (0.0 if self.calibrator.is_calibrated else None)
        avg_obj_px = float(np.mean(stable_px)) if stable_px else 0.0
        avg_conf = float(np.mean([d.confidence for d in detections])) if detections else 0.0

        total_latency_ms = (time.perf_counter() - t_start) * 1000.0
        self._frame_times.append(max(total_latency_ms / 1000.0, 1e-6))
        avg_frame_sec = float(np.mean(self._frame_times))
        processing_fps = 1.0 / avg_frame_sec if avg_frame_sec > 0 else 0.0

        device_label = getattr(getattr(self.detector, "device_info", None), "device", "cpu")

        if self.draw_overlays:
            annotated = self.render_overlay(
                frame=frame,
                tracks=tracks,
                object_speeds=object_speeds,
                belt_speed=belt_speed,
                processing_fps=processing_fps,
                inference_ms=self._last_inference_ms,
                avg_conf=avg_conf,
            )
        else:
            annotated = frame.copy()

        return FrameResult(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            annotated_frame=annotated,
            detections=detections,
            tracks=tracks,
            object_speeds=object_speeds,
            belt_speed=belt_speed,
            new_counting_events=new_events,
            total_passed=self.counter.total_count,
            forward_count=self.counter.forward_count,
            reverse_count=self.counter.reverse_count,
            visible_count=len(tracks),
            avg_object_speed_mps=avg_obj_mps,
            avg_object_speed_px_per_sec=avg_obj_px,
            avg_confidence=avg_conf,
            processing_fps=processing_fps,
            inference_latency_ms=self._last_inference_ms,
            total_latency_ms=total_latency_ms,
            device=str(device_label),
        )

    def render_overlay(
        self,
        frame: np.ndarray,
        tracks: Sequence[TrackedObject],
        object_speeds: Dict[int, ObjectSpeedEstimate],
        belt_speed: BeltSpeedEstimate,
        processing_fps: float,
        inference_ms: float,
        avg_conf: float,
    ) -> np.ndarray:
        """Draw industrial CCTV-style monitoring overlays onto a copy of the frame."""
        canvas = frame.copy()
        h, w = canvas.shape[:2]

        # 1. Belt ROI overlay (supports polygon or rectangle)
        rx, ry, rw, rh = belt_speed.roi_rect
        if belt_speed.is_reliable:
            roi_color = (0, 200, 140) if not belt_speed.is_stopped else (0, 165, 255)
        else:
            roi_color = (0, 80, 230)

        overlay = canvas.copy()
        if belt_speed.roi_polygon is not None and len(belt_speed.roi_polygon) >= 3:
            poly_arr = np.array(belt_speed.roi_polygon, dtype=np.int32)
            cv2.fillPoly(overlay, [poly_arr], roi_color)
            cv2.addWeighted(overlay, 0.08, canvas, 0.92, 0, canvas)
            cv2.polylines(canvas, [poly_arr], isClosed=True, color=roi_color, thickness=2)
            lbl_x = int(belt_speed.roi_polygon[0][0]) + 6
            lbl_y = max(46, int(belt_speed.roi_polygon[0][1]) - 8)
        else:
            cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), roi_color, -1)
            cv2.addWeighted(overlay, 0.08, canvas, 0.92, 0, canvas)
            cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), roi_color, 2)
            lbl_x = rx + 6
            lbl_y = max(46, ry - 8)

        if belt_speed.is_reliable:
            if belt_speed.is_stopped:
                roi_txt = f"BELT ROI [{belt_speed.method.upper()}]: STOPPED (0.00 m/s)"
            elif belt_speed.speed_mps is not None:
                roi_txt = (
                    f"BELT ROI [{belt_speed.method.upper()}]: "
                    f"{belt_speed.speed_mps:.2f} m/s ({belt_speed.speed_mpm:.1f} m/min)"
                )
            else:
                roi_txt = f"BELT ROI [{belt_speed.method.upper()}]: {belt_speed.speed_px_per_sec:.1f} px/s (uncal)"
        else:
            roi_txt = f"BELT ROI [{belt_speed.method.upper()}]: UNRELIABLE ({belt_speed.status_reason})"

        cv2.putText(
            canvas,
            roi_txt,
            (lbl_x, lbl_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            roi_color,
            2,
            cv2.LINE_AA,
        )

        # 2. Virtual counting line
        p1 = (int(round(self.counter.line_start[0])), int(round(self.counter.line_start[1])))
        p2 = (int(round(self.counter.line_end[0])), int(round(self.counter.line_end[1])))
        cv2.line(canvas, p1, p2, (0, 235, 255), 3, cv2.LINE_AA)
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        cv2.putText(
            canvas,
            f"COUNT LINE | PASSED: {self.counter.total_count}",
            (max(8, mid[0] - 95), max(28, p1[1] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 235, 255),
            2,
            cv2.LINE_AA,
        )

        # 3. Tracked objects + IDs + individual speeds
        counted_set = self.counter.counted_ids
        placed_labels: List[Tuple[int, int, int, int]] = []
        for tr in tracks:
            x1, y1, x2, y2 = [int(round(v)) for v in tr.bbox]
            cx, cy = int(round(tr.center[0])), int(round(tr.center[1]))
            is_counted = tr.track_id in counted_set
            box_color = (60, 220, 90) if is_counted else (255, 190, 40)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
            cv2.circle(canvas, (cx, cy), 4, (0, 255, 255), -1)

            est = object_speeds.get(tr.track_id)
            if est is not None and est.is_stable:
                if est.is_stopped:
                    spd_str = "STOPPED"
                elif est.speed_mps is not None:
                    spd_str = f"{est.speed_mps:.2f}m/s ({est.speed_mpm:.1f}m/m)"
                else:
                    spd_str = f"{est.speed_px_per_sec:.0f}px/s"
            else:
                spd_str = "measuring..."

            label = f"#{tr.track_id} {tr.class_name} {tr.confidence:.2f} | {spd_str}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            lx1 = max(2, min(x1, w - tw - 10))
            ly1 = max(36, y1 - th - 8)
            lx2 = lx1 + tw + 8
            ly2 = ly1 + th + 6

            # Stagger vertically if overlapping an already placed label
            for px1, py1, px2, py2 in placed_labels:
                if not (lx2 <= px1 or lx1 >= px2 or ly2 <= py1 or ly1 >= py2):
                    candidate_up = py1 - (th + 8)
                    if candidate_up >= 36:
                        ly1 = candidate_up
                    else:
                        ly1 = min(h - th - 8, y2 + 4)
                    ly2 = ly1 + th + 6
            placed_labels.append((lx1, ly1, lx2, ly2))

            cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), (20, 24, 30), -1)
            cv2.putText(
                canvas,
                label,
                (lx1 + 4, ly1 + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (245, 248, 255),
                1,
                cv2.LINE_AA,
            )

        # 4. Top industrial telemetry header bar
        cv2.rectangle(canvas, (0, 0), (w, 34), (15, 18, 24), -1)
        belt_hdr = (
            f"{belt_speed.speed_mps:.2f}m/s"
            if (belt_speed.is_reliable and belt_speed.speed_mps is not None)
            else (
                f"{belt_speed.speed_px_per_sec:.0f}px/s"
                if (belt_speed.is_reliable and belt_speed.speed_px_per_sec is not None)
                else "UNRELIABLE"
            )
        )
        header = (
            f"GUARDEX CV | PASSED: {self.counter.total_count} | VISIBLE: {len(tracks)} | "
            f"BELT: {belt_hdr} | FPS: {processing_fps:.1f} | INF: {inference_ms:.1f}ms | CONF: {avg_conf:.2f}"
        )
        cv2.putText(
            canvas,
            header,
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (225, 238, 255),
            1,
            cv2.LINE_AA,
        )

        return canvas
