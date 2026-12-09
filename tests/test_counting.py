"""Unit tests for virtual counting line logic (src/counting/object_counter.py)."""

from __future__ import annotations

import pytest

from src.counting.object_counter import ObjectCounter


def test_counts_single_crossing_once():
    counter = ObjectCounter(line_start=(500.0, 100.0), line_end=(500.0, 400.0), hysteresis_pixels=10.0)

    xs = [450, 470, 495, 505, 520, 540, 560]
    for i, x in enumerate(xs):
        counter.update([{"track_id": 1, "center": (x, 250.0), "confirmed": True}], frame_index=i, timestamp_sec=i * 0.04)

    assert counter.total_count == 1
    assert counter.forward_count == 1
    assert counter.reverse_count == 0
    assert counter.counted_ids == {1}


def test_prevents_oscillation_double_counting():
    counter = ObjectCounter(
        line_start=(500.0, 100.0),
        line_end=(500.0, 400.0),
        hysteresis_pixels=15.0,
        min_frames_between_crossings=2,
    )

    # Object approaches line and oscillates inside +/- 15px deadband
    xs = [460, 492, 504, 496, 505, 494, 506, 530, 480, 535]
    for i, x in enumerate(xs):
        counter.update([{"track_id": 7, "center": (x, 220.0), "confirmed": True}], frame_index=i, timestamp_sec=i * 0.04)

    assert counter.total_count == 1
    assert counter.counted_ids == {7}


def test_forward_and_reverse_directions():
    counter_both = ObjectCounter(line_start=(500.0, 100.0), line_end=(500.0, 400.0), direction="both", hysteresis_pixels=10.0)
    counter_pos = ObjectCounter(line_start=(500.0, 100.0), line_end=(500.0, 400.0), direction="positive", hysteresis_pixels=10.0)
    counter_neg = ObjectCounter(line_start=(500.0, 100.0), line_end=(500.0, 400.0), direction="negative", hysteresis_pixels=10.0)

    # Track 1 moves left->right (positive); Track 2 moves right->left (negative)
    seq = [
        (460.0, 540.0),
        (485.0, 515.0),
        (515.0, 485.0),
        (540.0, 460.0),
    ]
    for i, (x1, x2) in enumerate(seq):
        tracks = [
            {"track_id": 1, "center": (x1, 200.0), "confirmed": True},
            {"track_id": 2, "center": (x2, 300.0), "confirmed": True},
        ]
        counter_both.update(tracks, frame_index=i, timestamp_sec=i * 0.05)
        counter_pos.update(tracks, frame_index=i, timestamp_sec=i * 0.05)
        counter_neg.update(tracks, frame_index=i, timestamp_sec=i * 0.05)

    assert counter_both.total_count == 2
    assert counter_both.forward_count == 1
    assert counter_both.reverse_count == 1

    assert counter_pos.total_count == 1
    assert counter_pos.counted_ids == {1}

    assert counter_neg.total_count == 1
    assert counter_neg.counted_ids == {2}


def test_ignores_crossing_outside_line_span_and_unconfirmed():
    counter = ObjectCounter(
        line_start=(500.0, 150.0),
        line_end=(500.0, 350.0),
        hysteresis_pixels=10.0,
        require_confirmed_track=True,
    )

    for i, x in enumerate([460, 490, 520, 550]):
        counter.update(
            [
                {"track_id": 10, "center": (x, 50.0), "confirmed": True},    # outside y-span
                {"track_id": 11, "center": (x, 250.0), "confirmed": False},  # unconfirmed
                {"track_id": 12, "center": (x, 260.0), "confirmed": True},   # valid
            ],
            frame_index=i,
            timestamp_sec=i * 0.04,
        )

    assert counter.total_count == 1
    assert counter.counted_ids == {12}


def test_invalid_direction_raises():
    with pytest.raises(ValueError):
        ObjectCounter((0, 0), (0, 100), direction="sideways")
