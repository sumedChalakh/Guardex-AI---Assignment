"""Virtual counting line logic decoupled from detection models for unit testing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class CountingEvent:
    """Immutable record of a single object crossing the virtual counting line."""

    track_id: int
    direction: str  # "positive" or "negative"
    frame_index: int
    timestamp_sec: float
    position: Tuple[float, float]
    class_name: str = ""


@dataclass
class _TrackCrossingState:
    anchor_side: int  # -1 or +1
    last_position: Tuple[float, float]
    last_side: int
    last_crossed_frame: int = -10_000


class ObjectCounter:
    """Counts tracked objects crossing a configurable virtual line exactly once."""

    def __init__(
        self,
        line_start: Tuple[float, float],
        line_end: Tuple[float, float],
        direction: str = "both",
        hysteresis_pixels: float = 12.0,
        min_frames_between_crossings: int = 10,
        require_confirmed_track: bool = True,
    ) -> None:
        self.line_start = (float(line_start[0]), float(line_start[1]))
        self.line_end = (float(line_end[0]), float(line_end[1]))
        self.direction = direction.lower().strip()
        if self.direction not in {"both", "positive", "negative"}:
            raise ValueError(f"Invalid counting direction '{direction}'. Must be 'both', 'positive', or 'negative'.")

        self.hysteresis_pixels = max(0.0, float(hysteresis_pixels))
        self.min_frames_between_crossings = max(0, int(min_frames_between_crossings))
        self.require_confirmed_track = bool(require_confirmed_track)

        self._dx = self.line_end[0] - self.line_start[0]
        self._dy = self.line_end[1] - self.line_start[1]
        self._length = math.hypot(self._dx, self._dy)
        if self._length <= 1e-6:
            raise ValueError("Counting line endpoints must not be identical.")

        # Unit normal pointing to the 'positive' half-plane: (-dy, dx) / L
        # For a vertical line drawn top-to-bottom (dx=0, dy>0), normal points LEFT (-1, 0)?
        # Wait: (-dy, dx) for dy>0 gives (-1, 0), whereas (dy, -dx) gives (+1, 0) (left-to-right = positive).
        # Using (dy, -dx) / L makes left-to-right movement across a top-to-bottom vertical line "positive"!
        self._nx = self._dy / self._length
        self._ny = -self._dx / self._length

        self._states: Dict[int, _TrackCrossingState] = {}
        self._counted_ids: Set[int] = set()
        self._events: List[CountingEvent] = []
        self._forward_count = 0
        self._reverse_count = 0

    @classmethod
    def from_normalized_line(
        cls,
        line_normalized: Sequence[float],
        frame_width: int,
        frame_height: int,
        **kwargs,
    ) -> "ObjectCounter":
        """Create an ObjectCounter from normalized [x1, y1, x2, y2] coordinates."""
        if len(line_normalized) != 4:
            raise ValueError("line_normalized must contain 4 numbers: [x1, y1, x2, y2].")
        x1, y1, x2, y2 = [float(v) for v in line_normalized]
        return cls(
            line_start=(x1 * frame_width, y1 * frame_height),
            line_end=(x2 * frame_width, y2 * frame_height),
            **kwargs,
        )

    def update_line(self, line_start: Tuple[float, float], line_end: Tuple[float, float]) -> None:
        """Update the virtual line geometry without resetting historical counts."""
        dx = float(line_end[0]) - float(line_start[0])
        dy = float(line_end[1]) - float(line_start[1])
        length = math.hypot(dx, dy)
        if length <= 1e-6:
            raise ValueError("Counting line endpoints must not be identical.")
        self.line_start = (float(line_start[0]), float(line_start[1]))
        self.line_end = (float(line_end[0]), float(line_end[1]))
        self._dx = dx
        self._dy = dy
        self._length = length
        self._nx = dy / length
        self._ny = -dx / length

    def signed_distance(self, point: Tuple[float, float]) -> float:
        """Signed perpendicular distance from point to the counting line."""
        px, py = float(point[0]), float(point[1])
        return (px - self.line_start[0]) * self._nx + (py - self.line_start[1]) * self._ny

    def _segment_crosses_line_span(
        self, p_prev: Tuple[float, float], p_curr: Tuple[float, float], margin: float = 0.08
    ) -> bool:
        """Check whether the segment p_prev->p_curr crosses within the counting line segment span."""
        d_prev = self.signed_distance(p_prev)
        d_curr = self.signed_distance(p_curr)

        # Interpolate crossing parameter t along p_prev -> p_curr
        denom = d_prev - d_curr
        if abs(denom) <= 1e-9:
            t = 0.5
        else:
            t = d_prev / denom
            t = max(0.0, min(1.0, t))

        ix = p_prev[0] + t * (p_curr[0] - p_prev[0])
        iy = p_prev[1] + t * (p_curr[1] - p_prev[1])

        u = ((ix - self.line_start[0]) * self._dx + (iy - self.line_start[1]) * self._dy) / (
            self._length * self._length
        )
        return -margin <= u <= 1.0 + margin

    def update(
        self,
        tracks: Sequence[Dict],
        frame_index: int,
        timestamp_sec: float,
    ) -> List[CountingEvent]:
        """Process tracked objects for one frame and return newly triggered counting events.

        Each item in `tracks` should expose:
          - `track_id`: int
          - `center`: (cx, cy) tuple (or `bbox`: [x1, y1, x2, y2])
          - optional `confirmed`: bool (defaults to True)
          - optional `class_name`: str
        """
        new_events: List[CountingEvent] = []

        for tr in tracks:
            track_id = int(tr["track_id"])
            if "center" in tr:
                cx, cy = float(tr["center"][0]), float(tr["center"][1])
            else:
                x1, y1, x2, y2 = tr["bbox"]
                cx = 0.5 * (float(x1) + float(x2))
                cy = 0.5 * (float(y1) + float(y2))

            confirmed = bool(tr.get("confirmed", True))
            class_name = str(tr.get("class_name", ""))
            point = (cx, cy)

            d = self.signed_distance(point)
            raw_side = 1 if d >= 0.0 else -1

            if track_id not in self._states:
                self._states[track_id] = _TrackCrossingState(
                    anchor_side=raw_side,
                    last_position=point,
                    last_side=raw_side,
                )
                continue

            state = self._states[track_id]
            prev_pos = state.last_position
            state.last_position = point
            state.last_side = raw_side

            # Require clearing the hysteresis band on the opposite side before confirming a crossing
            if raw_side == state.anchor_side:
                continue

            if abs(d) < self.hysteresis_pixels:
                # Still inside the oscillation deadband; do not flip anchor_side or count
                continue

            # Confirmed transition from anchor_side -> raw_side across the deadband
            cross_dir = "positive" if (state.anchor_side < 0 and raw_side > 0) else "negative"
            in_span = self._segment_crosses_line_span(prev_pos, point)
            state.anchor_side = raw_side

            if not in_span:
                continue
            if self.require_confirmed_track and not confirmed:
                continue
            if (frame_index - state.last_crossed_frame) < self.min_frames_between_crossings:
                continue
            if track_id in self._counted_ids:
                continue

            direction_allowed = (
                self.direction == "both"
                or self.direction == cross_dir
            )
            if not direction_allowed:
                continue

            self._counted_ids.add(track_id)
            state.last_crossed_frame = frame_index
            if cross_dir == "positive":
                self._forward_count += 1
            else:
                self._reverse_count += 1

            event = CountingEvent(
                track_id=track_id,
                direction=cross_dir,
                frame_index=frame_index,
                timestamp_sec=float(timestamp_sec),
                position=point,
                class_name=class_name,
            )
            self._events.append(event)
            new_events.append(event)

        return new_events

    @property
    def total_count(self) -> int:
        return len(self._counted_ids)

    @property
    def forward_count(self) -> int:
        return self._forward_count

    @property
    def reverse_count(self) -> int:
        return self._reverse_count

    @property
    def counted_ids(self) -> Set[int]:
        return set(self._counted_ids)

    @property
    def events(self) -> List[CountingEvent]:
        return list(self._events)

    def reset(self) -> None:
        self._states.clear()
        self._counted_ids.clear()
        self._events.clear()
        self._forward_count = 0
        self._reverse_count = 0
