"""Multi-object tracking wrapper using ByteTrack with IoU/Kalman fallback."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.detection.detector import Detection
from src.utils.logger import setup_logger

logger = setup_logger("guardex.tracker")


@dataclass(frozen=True)
class TrackedObject:
    """Tracked object state for a single frame."""

    track_id: int
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str
    confirmed: bool
    hits: int
    age: int

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))

    def to_dict(self) -> Dict:
        return {
            "track_id": self.track_id,
            "bbox": self.bbox,
            "center": self.center,
            "confidence": self.confidence,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confirmed": self.confirmed,
            "hits": self.hits,
            "age": self.age,
        }


class _DetectionsAdapter:
    """Minimal adapter matching Ultralytics BYTETracker.update() expected Results-like interface."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = xyxy.astype(np.float32)
        self.conf = conf.astype(np.float32)
        self.cls = cls.astype(np.float32)
        n = len(self.xyxy)
        if n > 0:
            w = self.xyxy[:, 2] - self.xyxy[:, 0]
            h = self.xyxy[:, 3] - self.xyxy[:, 1]
            cx = self.xyxy[:, 0] + 0.5 * w
            cy = self.xyxy[:, 1] + 0.5 * h
            self.xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)
        else:
            self.xywh = np.empty((0, 4), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.xyxy)

    def __getitem__(self, idx) -> "_DetectionsAdapter":
        return _DetectionsAdapter(self.xyxy[idx], self.conf[idx], self.cls[idx])


class _FallbackTrack:
    def __init__(self, track_id: int, det: Detection) -> None:
        self.track_id = track_id
        self.bbox = det.bbox
        self.vx = 0.0
        self.vy = 0.0
        self.confidence = det.confidence
        self.class_id = det.class_id
        self.class_name = det.class_name
        self.hits = 1
        self.time_since_update = 0
        self.age = 1

    def predict(self) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + self.vx, y1 + self.vy, x2 + self.vx, y2 + self.vy)

    def update(self, det: Detection) -> None:
        px1, py1, px2, py2 = self.bbox
        cx_prev = 0.5 * (px1 + px2)
        cy_prev = 0.5 * (py1 + py2)
        cx_new, cy_new = det.center
        self.vx = 0.5 * self.vx + 0.5 * (cx_new - cx_prev)
        self.vy = 0.5 * self.vy + 0.5 * (cy_new - cy_prev)
        self.bbox = det.bbox
        self.confidence = det.confidence
        self.class_id = det.class_id
        self.class_name = det.class_name
        self.hits += 1
        self.time_since_update = 0


def _compute_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class ObjectTracker:
    """Persistent multi-object tracker backed by Ultralytics ByteTrack with IoU fallback."""

    def __init__(
        self,
        tracker_type: str = "bytetrack",
        track_high_thresh: float = 0.25,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.25,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        min_track_hits: int = 2,
        frame_rate: int = 30,
        class_names: Optional[Dict[int, str]] = None,
    ) -> None:
        self.tracker_type = tracker_type.lower().strip()
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        self.track_buffer = int(track_buffer)
        self.match_thresh = float(match_thresh)
        self.min_track_hits = max(1, int(min_track_hits))
        self.frame_rate = max(1, int(frame_rate))
        self.class_names = class_names or {}

        self._byte_tracker = None
        self._hits_by_id: Dict[int, int] = {}
        self._age_by_id: Dict[int, int] = {}
        self._fallback_tracks: List[_FallbackTrack] = []
        self._next_id = 1

        if self.tracker_type == "bytetrack":
            self._init_bytetrack()

    def _init_bytetrack(self) -> None:
        try:
            import inspect
            from ultralytics.trackers.byte_tracker import BYTETracker

            args = SimpleNamespace(
                tracker_type="bytetrack",
                track_high_thresh=self.track_high_thresh,
                track_low_thresh=self.track_low_thresh,
                new_track_thresh=self.new_track_thresh,
                track_buffer=self.track_buffer,
                match_thresh=self.match_thresh,
                fuse_score=True,
            )
            sig = inspect.signature(BYTETracker.__init__)
            if "frame_rate" in sig.parameters:
                self._byte_tracker = BYTETracker(args, frame_rate=self.frame_rate)
            else:
                self._byte_tracker = BYTETracker(args)
        except Exception as exc:
            logger.warning("BYTETracker unavailable (%s); using built-in IoU tracker fallback.", exc)
            self._byte_tracker = None
            self.tracker_type = "custom_iou"

    def set_class_names(self, class_names: Dict[int, str]) -> None:
        self.class_names = dict(class_names)

    def update(
        self,
        detections: Sequence[Detection],
        frame_bgr: Optional[np.ndarray] = None,
    ) -> List[TrackedObject]:
        """Update tracker with current frame detections and return active tracks."""
        if self._byte_tracker is not None and self.tracker_type == "bytetrack":
            return self._update_bytetrack(detections, frame_bgr)
        return self._update_fallback(detections)

    def _update_bytetrack(
        self,
        detections: Sequence[Detection],
        frame_bgr: Optional[np.ndarray],
    ) -> List[TrackedObject]:
        if detections:
            xyxy = np.array([d.bbox for d in detections], dtype=np.float32)
            conf = np.array([d.confidence for d in detections], dtype=np.float32)
            cls = np.array([d.class_id for d in detections], dtype=np.float32)
        else:
            xyxy = np.empty((0, 4), dtype=np.float32)
            conf = np.empty((0,), dtype=np.float32)
            cls = np.empty((0,), dtype=np.float32)

        adapter = _DetectionsAdapter(xyxy, conf, cls)
        tracks_arr = self._byte_tracker.update(adapter, img=frame_bgr)  # type: ignore[union-attr]

        results: List[TrackedObject] = []
        if tracks_arr is None or len(tracks_arr) == 0:
            return results

        # Ultralytics BYTETracker returns rows: [x1, y1, x2, y2, track_id, score, cls, idx]
        for row in tracks_arr:
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            tid = int(row[4])
            score = float(row[5]) if len(row) > 5 else 1.0
            cid = int(row[6]) if len(row) > 6 else 0
            cname = self.class_names.get(cid, str(cid))

            hits = self._hits_by_id.get(tid, 0) + 1
            self._hits_by_id[tid] = hits
            age = self._age_by_id.get(tid, 0) + 1
            self._age_by_id[tid] = age

            results.append(
                TrackedObject(
                    track_id=tid,
                    bbox=(x1, y1, x2, y2),
                    confidence=score,
                    class_id=cid,
                    class_name=cname,
                    confirmed=(hits >= self.min_track_hits),
                    hits=hits,
                    age=age,
                )
            )
        return results

    def _update_fallback(self, detections: Sequence[Detection]) -> List[TrackedObject]:
        """Lightweight IoU + velocity prediction fallback tracker."""
        for tr in self._fallback_tracks:
            tr.age += 1
            tr.time_since_update += 1

        matched_tr = set()
        matched_det = set()

        if self._fallback_tracks and detections:
            pairs: List[Tuple[float, int, int]] = []
            for ti, tr in enumerate(self._fallback_tracks):
                pred_box = tr.predict()
                for di, det in enumerate(detections):
                    iou = _compute_iou(pred_box, det.bbox)
                    if iou >= (1.0 - self.match_thresh):
                        pairs.append((iou, ti, di))
            pairs.sort(key=lambda item: item[0], reverse=True)
            for _, ti, di in pairs:
                if ti in matched_tr or di in matched_det:
                    continue
                self._fallback_tracks[ti].update(detections[di])
                matched_tr.add(ti)
                matched_det.add(di)

        for di, det in enumerate(detections):
            if di not in matched_det and det.confidence >= self.new_track_thresh:
                self._fallback_tracks.append(_FallbackTrack(self._next_id, det))
                self._next_id += 1

        self._fallback_tracks = [
            tr for tr in self._fallback_tracks if tr.time_since_update <= self.track_buffer
        ]

        results: List[TrackedObject] = []
        for tr in self._fallback_tracks:
            if tr.time_since_update == 0:
                results.append(
                    TrackedObject(
                        track_id=tr.track_id,
                        bbox=tr.bbox,
                        confidence=tr.confidence,
                        class_id=tr.class_id,
                        class_name=tr.class_name,
                        confirmed=(tr.hits >= self.min_track_hits),
                        hits=tr.hits,
                        age=tr.age,
                    )
                )
        return results

    def reset(self) -> None:
        self._hits_by_id.clear()
        self._age_by_id.clear()
        self._fallback_tracks.clear()
        self._next_id = 1
        if self.tracker_type == "bytetrack":
            self._init_bytetrack()
