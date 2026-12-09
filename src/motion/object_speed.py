"""Individual tracked object speed estimation using timestamped multi-frame history."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Sequence, Tuple

from src.calibration.calibrator import Calibrator


@dataclass(frozen=True)
class ObjectSpeedEstimate:
    """Speed measurement for a single tracked object."""

    track_id: int
    speed_px_per_sec: float
    speed_mps: Optional[float]
    speed_mpm: Optional[float]
    is_calibrated: bool
    is_stable: bool
    is_stopped: bool
    sample_count: int
    elapsed_sec: float


@dataclass
class _TrackMotionHistory:
    samples: Deque[Tuple[float, float, float]]  # (timestamp_sec, cx, cy)
    smoothed_px_per_sec: Optional[float] = None
    last_timestamp_sec: Optional[float] = None
    consecutive_low_motion_frames: int = 0


class ObjectSpeedEstimator:
    """Estimates individual object velocity = displacement / elapsed_time with adaptive smoothing."""

    def __init__(
        self,
        calibrator: Optional[Calibrator] = None,
        history_window_seconds: float = 0.75,
        recent_window_seconds: float = 0.28,
        min_samples: int = 4,
        min_elapsed_seconds: float = 0.12,
        smoothing_alpha: float = 0.35,
        stop_speed_threshold_mps: float = 0.03,
        stop_speed_threshold_px_per_sec: float = 5.0,
        stop_consecutive_frames: int = 4,
        stop_step_px_threshold: float = 1.6,
        max_gap_seconds: float = 0.5,
        max_plausible_mps: float = 15.0,
        max_plausible_px_per_sec: float = 4000.0,
    ) -> None:
        self.calibrator = calibrator or Calibrator.uncalibrated()
        self.history_window_seconds = max(0.05, float(history_window_seconds))
        self.recent_window_seconds = max(0.05, min(self.history_window_seconds, float(recent_window_seconds)))
        self.min_samples = max(2, int(min_samples))
        self.min_elapsed_seconds = max(1e-3, float(min_elapsed_seconds))
        self.smoothing_alpha = min(1.0, max(0.01, float(smoothing_alpha)))
        self.stop_speed_threshold_mps = max(0.0, float(stop_speed_threshold_mps))
        self.stop_speed_threshold_px_per_sec = max(0.0, float(stop_speed_threshold_px_per_sec))
        self.stop_consecutive_frames = max(2, int(stop_consecutive_frames))
        self.stop_step_px_threshold = max(0.1, float(stop_step_px_threshold))
        self.max_gap_seconds = max(0.05, float(max_gap_seconds))
        self.max_plausible_mps = max(0.1, float(max_plausible_mps))
        self.max_plausible_px_per_sec = max(10.0, float(max_plausible_px_per_sec))

        self._histories: Dict[int, _TrackMotionHistory] = {}
        self._latest: Dict[int, ObjectSpeedEstimate] = {}

    def set_calibrator(self, calibrator: Calibrator) -> None:
        self.calibrator = calibrator

    def _effective_stop_px_per_sec(self) -> float:
        if self.calibrator.is_calibrated and self.calibrator.pixels_per_meter is not None:
            return self.stop_speed_threshold_mps * self.calibrator.pixels_per_meter
        return self.stop_speed_threshold_px_per_sec

    def update(
        self,
        tracks: Sequence[Dict],
        timestamp_sec: float,
    ) -> Dict[int, ObjectSpeedEstimate]:
        """Update histories for active tracks and return current speed estimates."""
        ts = float(timestamp_sec)
        active_ids = set()
        results: Dict[int, ObjectSpeedEstimate] = {}
        stop_px_s = self._effective_stop_px_per_sec()

        for tr in tracks:
            track_id = int(tr["track_id"])
            active_ids.add(track_id)

            if "center" in tr:
                cx, cy = float(tr["center"][0]), float(tr["center"][1])
            else:
                x1, y1, x2, y2 = tr["bbox"]
                cx = 0.5 * (float(x1) + float(x2))
                cy = 0.5 * (float(y1) + float(y2))

            hist = self._histories.get(track_id)
            if hist is None:
                hist = _TrackMotionHistory(samples=deque())
                self._histories[track_id] = hist

            if hist.last_timestamp_sec is not None:
                gap = ts - hist.last_timestamp_sec
                if gap <= 0.0:
                    if track_id in self._latest:
                        results[track_id] = self._latest[track_id]
                    continue
                if gap > self.max_gap_seconds:
                    # Temporary tracking loss resets window so we do not fabricate zero or spike speeds
                    hist.samples.clear()
                    hist.smoothed_px_per_sec = None
                    hist.consecutive_low_motion_frames = 0
                elif hist.samples:
                    _, prev_x, prev_y = hist.samples[-1]
                    step_px = math.hypot(cx - prev_x, cy - prev_y)
                    step_speed = step_px / gap
                    if step_px <= self.stop_step_px_threshold and step_speed <= max(stop_px_s * 1.5, 14.0):
                        hist.consecutive_low_motion_frames += 1
                    else:
                        hist.consecutive_low_motion_frames = 0

            hist.samples.append((ts, cx, cy))
            hist.last_timestamp_sec = ts

            cutoff = ts - self.history_window_seconds
            while len(hist.samples) > 2 and hist.samples[0][0] < cutoff:
                hist.samples.popleft()

            estimate = self._compute_estimate(track_id, hist)
            self._latest[track_id] = estimate
            results[track_id] = estimate

        stale_ids = [
            tid
            for tid, hist in self._histories.items()
            if tid not in active_ids
            and hist.last_timestamp_sec is not None
            and (ts - hist.last_timestamp_sec) > max(self.max_gap_seconds * 2.0, 2.0)
        ]
        for tid in stale_ids:
            self._histories.pop(tid, None)
            self._latest.pop(tid, None)

        return results

    def _compute_recent_speed(self, hist: _TrackMotionHistory) -> Optional[float]:
        """Compute velocity over the shorter recent sub-window for responsive acceleration/braking."""
        if len(hist.samples) < 3:
            return None
        t_end, x_end, y_end = hist.samples[-1]
        cutoff = t_end - self.recent_window_seconds

        anchor = None
        for sample in hist.samples:
            if sample[0] >= cutoff:
                anchor = sample
                break
        if anchor is None or anchor is hist.samples[-1]:
            return None

        elapsed_recent = t_end - anchor[0]
        if elapsed_recent < min(0.08, self.min_elapsed_seconds):
            return None

        return math.hypot(x_end - anchor[1], y_end - anchor[2]) / elapsed_recent

    def _compute_estimate(self, track_id: int, hist: _TrackMotionHistory) -> ObjectSpeedEstimate:
        n = len(hist.samples)
        if n < 2:
            return ObjectSpeedEstimate(
                track_id=track_id,
                speed_px_per_sec=0.0,
                speed_mps=0.0 if self.calibrator.is_calibrated else None,
                speed_mpm=0.0 if self.calibrator.is_calibrated else None,
                is_calibrated=self.calibrator.is_calibrated,
                is_stable=False,
                is_stopped=False,
                sample_count=n,
                elapsed_sec=0.0,
            )

        t0, x0, y0 = hist.samples[0]
        t1, x1, y1 = hist.samples[-1]
        elapsed = t1 - t0

        if n < self.min_samples or elapsed < self.min_elapsed_seconds:
            return ObjectSpeedEstimate(
                track_id=track_id,
                speed_px_per_sec=0.0,
                speed_mps=0.0 if self.calibrator.is_calibrated else None,
                speed_mpm=0.0 if self.calibrator.is_calibrated else None,
                is_calibrated=self.calibrator.is_calibrated,
                is_stable=False,
                is_stopped=False,
                sample_count=n,
                elapsed_sec=elapsed,
            )

        full_px_per_sec = math.hypot(x1 - x0, y1 - y0) / elapsed
        recent_px_per_sec = self._compute_recent_speed(hist)
        stop_px_s = self._effective_stop_px_per_sec()

        # Immediate stop detection on consecutive low-displacement frames confirmed over the stop-tail span
        if hist.consecutive_low_motion_frames >= self.stop_consecutive_frames and n > self.stop_consecutive_frames:
            st_t0, st_x0, st_y0 = hist.samples[-(self.stop_consecutive_frames + 1)]
            st_dt = max(1e-6, t1 - st_t0)
            st_speed = math.hypot(x1 - st_x0, y1 - st_y0) / st_dt
            if st_speed <= max(stop_px_s * 1.5, 16.0):
                hist.smoothed_px_per_sec = 0.0
                return ObjectSpeedEstimate(
                    track_id=track_id,
                    speed_px_per_sec=0.0,
                    speed_mps=0.0 if self.calibrator.is_calibrated else None,
                    speed_mpm=0.0 if self.calibrator.is_calibrated else None,
                    is_calibrated=self.calibrator.is_calibrated,
                    is_stable=True,
                    is_stopped=True,
                    sample_count=n,
                    elapsed_sec=elapsed,
                )

        # Blend recent sub-window with full window; prioritize recent sub-window during acceleration/braking
        effective_alpha = self.smoothing_alpha
        if recent_px_per_sec is not None:
            divergence = abs(recent_px_per_sec - full_px_per_sec)
            if divergence > 0.25 * max(full_px_per_sec, 12.0):
                raw_px_per_sec = recent_px_per_sec
                effective_alpha = min(1.0, self.smoothing_alpha * 1.6)
            else:
                raw_px_per_sec = 0.65 * recent_px_per_sec + 0.35 * full_px_per_sec
        else:
            raw_px_per_sec = full_px_per_sec

        # Guard against single-frame ID jump / tracker glitch spikes
        if self.calibrator.is_calibrated:
            raw_mps = self.calibrator.px_per_sec_to_mps(raw_px_per_sec)
            if raw_mps is not None and raw_mps > self.max_plausible_mps:
                prev_px = hist.smoothed_px_per_sec or 0.0
                prev_mps = self.calibrator.px_per_sec_to_mps(prev_px)
                return ObjectSpeedEstimate(
                    track_id=track_id,
                    speed_px_per_sec=prev_px,
                    speed_mps=prev_mps,
                    speed_mpm=self.calibrator.mps_to_mpm(prev_mps or 0.0),
                    is_calibrated=True,
                    is_stable=False,
                    is_stopped=False,
                    sample_count=n,
                    elapsed_sec=elapsed,
                )
        elif raw_px_per_sec > self.max_plausible_px_per_sec:
            return ObjectSpeedEstimate(
                track_id=track_id,
                speed_px_per_sec=hist.smoothed_px_per_sec or 0.0,
                speed_mps=None,
                speed_mpm=None,
                is_calibrated=False,
                is_stable=False,
                is_stopped=False,
                sample_count=n,
                elapsed_sec=elapsed,
            )

        if hist.smoothed_px_per_sec is None:
            smoothed_px = raw_px_per_sec
        else:
            smoothed_px = (
                effective_alpha * raw_px_per_sec
                + (1.0 - effective_alpha) * hist.smoothed_px_per_sec
            )
        hist.smoothed_px_per_sec = smoothed_px

        if self.calibrator.is_calibrated:
            mps = self.calibrator.px_per_sec_to_mps(smoothed_px)
            assert mps is not None
            is_stopped = mps < self.stop_speed_threshold_mps
            if is_stopped:
                mps = 0.0
                smoothed_px = 0.0
            mpm = self.calibrator.mps_to_mpm(mps)
            return ObjectSpeedEstimate(
                track_id=track_id,
                speed_px_per_sec=smoothed_px,
                speed_mps=mps,
                speed_mpm=mpm,
                is_calibrated=True,
                is_stable=True,
                is_stopped=is_stopped,
                sample_count=n,
                elapsed_sec=elapsed,
            )

        is_stopped = smoothed_px < self.stop_speed_threshold_px_per_sec
        if is_stopped:
            smoothed_px = 0.0
        return ObjectSpeedEstimate(
            track_id=track_id,
            speed_px_per_sec=smoothed_px,
            speed_mps=None,
            speed_mpm=None,
            is_calibrated=False,
            is_stable=True,
            is_stopped=is_stopped,
            sample_count=n,
            elapsed_sec=elapsed,
        )

    def get_latest(self, track_id: int) -> Optional[ObjectSpeedEstimate]:
        return self._latest.get(track_id)

    def reset(self) -> None:
        self._histories.clear()
        self._latest.clear()
