"""Video capture, buffering, resizing, and writer utilities."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np

from src.utils.logger import setup_logger

logger = setup_logger("guardex.video")


@dataclass
class FramePacket:
    """Container for a captured video frame and its metadata."""

    frame: np.ndarray
    frame_index: int
    timestamp_sec: float
    source_fps: float


class VideoSource:
    """Unified video/camera reader with graceful EOF, disconnect handling, and optional buffering."""

    def __init__(
        self,
        source: Union[int, str, Path],
        target_size: Optional[Tuple[int, int]] = None,
        use_threading: bool = False,
        queue_size: int = 4,
        max_consecutive_failures: int = 10,
    ) -> None:
        self.raw_source = source
        self.is_camera = isinstance(source, int) or (
            isinstance(source, str) and source.isdigit()
        )
        if isinstance(source, str) and source.isdigit():
            self.capture_arg: Union[int, str] = int(source)
        else:
            self.capture_arg = str(source)

        self.target_size = target_size
        self.use_threading = bool(use_threading and self.is_camera)
        self.queue_size = max(1, int(queue_size))
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))

        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_index = 0
        self._source_fps = 30.0
        self._total_frames = 0
        self._start_wall_time = 0.0
        self._opened = False

        self._queue: queue.Queue[Optional[FramePacket]] = queue.Queue(maxsize=self.queue_size)
        self._stop_event = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None
        self._disconnect_reason: Optional[str] = None

    @property
    def is_opened(self) -> bool:
        return self._opened and self._cap is not None and self._cap.isOpened()

    @property
    def source_fps(self) -> float:
        return self._source_fps

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def disconnect_reason(self) -> Optional[str]:
        return self._disconnect_reason

    def open(self) -> bool:
        """Open the video file or camera device."""
        if not self.is_camera:
            path = Path(str(self.capture_arg))
            if not path.exists() and "://" not in str(self.capture_arg):
                self._disconnect_reason = f"Video file does not exist: {path}"
                logger.error(self._disconnect_reason)
                return False

        backend = cv2.CAP_DSHOW if (self.is_camera and hasattr(cv2, "CAP_DSHOW")) else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(self.capture_arg, backend)
        if not self._cap.isOpened() and backend != cv2.CAP_ANY:
            self._cap.release()
            self._cap = cv2.VideoCapture(self.capture_arg)

        if not self._cap.isOpened():
            self._disconnect_reason = f"Unable to open video source: {self.capture_arg}"
            logger.error(self._disconnect_reason)
            self._opened = False
            return False

        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._source_fps = fps if 1.0 <= fps <= 240.0 else 30.0
        self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._frame_index = 0
        self._start_wall_time = time.perf_counter()
        self._opened = True
        self._disconnect_reason = None

        if self.use_threading:
            self._stop_event.clear()
            self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._reader_thread.start()

        return True

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        if self.target_size is not None:
            w, h = self.target_size
            if frame.shape[1] != w or frame.shape[0] != h:
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        return frame

    def _reader_loop(self) -> None:
        failures = 0
        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                self._disconnect_reason = "Camera connection lost."
                break
            ok, frame = self._cap.read()
            if not ok or frame is None:
                failures += 1
                if failures >= self.max_consecutive_failures:
                    self._disconnect_reason = "Camera read failed repeatedly (disconnected)."
                    break
                time.sleep(0.01)
                continue

            failures = 0
            ts = time.perf_counter() - self._start_wall_time
            pkt = FramePacket(
                frame=self._preprocess(frame),
                frame_index=self._frame_index,
                timestamp_sec=ts,
                source_fps=self._source_fps,
            )
            self._frame_index += 1
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._queue.put(pkt, timeout=0.05)
            except queue.Full:
                pass

        try:
            self._queue.put(None, timeout=0.05)
        except queue.Full:
            pass

    def read(self) -> Optional[FramePacket]:
        """Read next frame packet, or None on EOF / disconnection."""
        if not self.is_opened:
            return None

        if self.use_threading:
            try:
                pkt = self._queue.get(timeout=2.0)
                return pkt
            except queue.Empty:
                self._disconnect_reason = "Timed out waiting for camera frame."
                return None

        failures = 0
        while failures < self.max_consecutive_failures:
            ok, frame = self._cap.read()  # type: ignore[union-attr]
            if ok and frame is not None:
                if self.is_camera:
                    ts = time.perf_counter() - self._start_wall_time
                else:
                    pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)  # type: ignore[union-attr]
                    if pos_msec > 0.0:
                        ts = pos_msec / 1000.0
                    else:
                        ts = self._frame_index / max(self._source_fps, 1.0)
                pkt = FramePacket(
                    frame=self._preprocess(frame),
                    frame_index=self._frame_index,
                    timestamp_sec=ts,
                    source_fps=self._source_fps,
                )
                self._frame_index += 1
                return pkt

            if not self.is_camera:
                self._disconnect_reason = "End of video file reached."
                return None

            failures += 1
            time.sleep(0.01)

        self._disconnect_reason = "Camera disconnected after consecutive read failures."
        logger.warning(self._disconnect_reason)
        return None

    def release(self) -> None:
        """Release capture resources cleanly."""
        self._stop_event.set()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._opened = False

    def __enter__(self) -> "VideoSource":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


def create_video_writer(
    output_path: str | Path,
    fps: float,
    frame_size: Tuple[int, int],
) -> cv2.VideoWriter:
    """Create a reliable MP4 VideoWriter with codec fallback."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = int(frame_size[0]), int(frame_size[1])
    safe_fps = float(fps) if fps > 0 else 25.0

    for codec in ("mp4v", "avc1", "XVID"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(out), fourcc, safe_fps, (w, h))
        if writer.isOpened():
            return writer
        writer.release()

    raise RuntimeError(f"Failed to initialize VideoWriter for {out}")
