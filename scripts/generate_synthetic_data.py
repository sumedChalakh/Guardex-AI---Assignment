"""Synthetic factory CCTV conveyor video and ground-truth generator."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import setup_logger
from src.utils.video_utils import create_video_writer

logger = setup_logger("guardex.synthetic")


@dataclass
class SimObject:
    """Simulated physical item moving along the conveyor belt in world space (meters)."""

    gt_id: int
    kind: str  # "cup" | "orange" | "clock" | "apple"
    spawn_time: float
    x_m: float
    y_m: float
    scale: float
    speed_factor: float  # 1.0 = moves with belt; >1.0 or <1.0 = independent slip/motion
    color_bgr: Tuple[int, int, int]
    accent_bgr: Tuple[int, int, int]
    active: bool = False
    crossed: bool = False


def _make_belt_texture_tile(width_px: int, height_px: int, seed: int = 42) -> np.ndarray:
    """Create a tileable textured rubber conveyor belt surface with subtle cleats and wear."""
    rng = np.random.default_rng(seed)
    base = np.full((height_px, width_px, 3), (68, 72, 76), dtype=np.float32)

    coarse = rng.normal(0.0, 9.5, (height_px // 4, width_px // 4)).astype(np.float32)
    coarse = cv2.resize(coarse, (width_px, height_px), interpolation=cv2.INTER_LINEAR)
    fine = rng.normal(0.0, 5.5, (height_px, width_px)).astype(np.float32)

    tex = base + coarse[..., None] + fine[..., None]

    # Periodic transverse belt ribs / seams every 112 px
    for x in range(0, width_px, 112):
        cv2.line(tex, (x, 0), (x, height_px), (52, 56, 60), 2)
        cv2.line(tex, (x + 2, 0), (x + 2, height_px), (88, 92, 96), 1)

    # Longitudinal wear tracks
    for y_frac in (0.25, 0.50, 0.75):
        yy = int(y_frac * height_px)
        cv2.line(tex, (0, yy), (width_px, yy), (60, 64, 68), 2)

    # High-contrast belt surface specks/scuffs for optical flow corners
    for _ in range(420):
        px = int(rng.integers(0, width_px))
        py = int(rng.integers(4, height_px - 4))
        rad = int(rng.integers(1, 4))
        val = int(rng.integers(42, 118))
        cv2.circle(tex, (px, py), rad, (val, val + 2, val + 3), -1)

    return np.clip(tex, 0, 255).astype(np.uint8)


def _draw_3d_object_on_frame(
    frame: np.ndarray,
    obj: SimObject,
    center_px: Tuple[float, float],
    persp_scale: float,
) -> Tuple[float, float, float, float]:
    """Render a 3D-shaded upright object standing on the belt and return image bbox."""
    fh, fw = frame.shape[:2]
    cx, cy = int(round(center_px[0])), int(round(center_px[1]))
    s = obj.scale * persp_scale

    if obj.kind == "cup":
        cw = max(28, int(round(62 * s)))
        ch = max(32, int(round(70 * s)))
        x1 = cx - cw // 2
        y1 = cy - ch // 2
        x2 = x1 + cw
        y2 = y1 + ch

        # Cast shadow on belt
        if 0 <= cx + 6 < fw and 0 <= y2 + 2 < fh:
            cv2.ellipse(frame, (cx + 8, min(fh - 2, y2)), (cw // 2, max(6, cw // 5)), 0, 0, 360, (35, 38, 42), -1)

        for dx in range(cw):
            px = x1 + dx
            if not (0 <= px < fw):
                continue
            t = abs(dx - cw * 0.30) / max(1.0, cw * 0.70)
            shade = max(0.38, 1.0 - 0.55 * t)
            col = (
                int(obj.color_bgr[0] * shade),
                int(obj.color_bgr[1] * shade),
                int(obj.color_bgr[2] * shade),
            )
            py1 = max(0, y1)
            py2 = min(fh, y2)
            if py2 > py1:
                frame[py1:py2, px] = col

        if 0 <= cx < fw and 0 <= y1 < fh:
            cv2.ellipse(frame, (cx, y1), (max(6, cw // 2), max(4, int(11 * s))), 0, 0, 360, obj.accent_bgr, -1)
            cv2.ellipse(frame, (cx, y1), (max(4, cw // 2 - 5), max(3, int(7 * s))), 0, 0, 360, (42, 28, 22), -1)
        if 0 <= x2 < fw and 0 <= cy < fh:
            cv2.ellipse(frame, (x2, cy), (max(5, int(15 * s)), max(6, int(18 * s))), 0, -90, 90, obj.color_bgr, max(2, int(5 * s)))
        bx2 = x2 + int(15 * s)
        by1 = y1 - int(11 * s)
        return (
            float(max(0, x1)),
            float(max(0, by1)),
            float(min(fw - 1, bx2)),
            float(min(fh - 1, y2)),
        )

    if obj.kind == "clock":
        rad = max(20, int(round(40 * s)))
        # Cast shadow
        cv2.circle(frame, (min(fw - 1, cx + 6), min(fh - 1, cy + 7)), rad, (36, 39, 43), -1)
        cv2.circle(frame, (cx, cy), rad, (215, 218, 224), -1)
        cv2.circle(frame, (cx, cy), rad, obj.color_bgr, max(2, int(4 * s)))
        inner_r = max(12, rad - max(3, int(6 * s)))
        cv2.circle(frame, (cx, cy), inner_r, (246, 246, 249), -1)
        for deg in range(0, 360, 30):
            r = math.radians(deg)
            p_in = (int(cx + (inner_r - 6) * math.cos(r)), int(cy + (inner_r - 6) * math.sin(r)))
            p_out = (int(cx + (inner_r - 1) * math.cos(r)), int(cy + (inner_r - 1) * math.sin(r)))
            cv2.line(frame, p_in, p_out, (30, 30, 35), 2)
        cv2.line(frame, (cx, cy), (cx, cy - int(inner_r * 0.62)), (20, 20, 25), 3)
        cv2.line(frame, (cx, cy), (cx + int(inner_r * 0.55), cy + int(inner_r * 0.18)), (25, 25, 180), 2)
        return (
            float(max(0, cx - rad)),
            float(max(0, cy - rad)),
            float(min(fw - 1, cx + rad)),
            float(min(fh - 1, cy + rad)),
        )

    # Shaded 3D sphere ("orange" or "apple")
    rad = max(18, int(round(36 * s)))
    cv2.ellipse(frame, (min(fw - 1, cx + 7), min(fh - 1, cy + rad - 2)), (rad, max(5, rad // 3)), 0, 0, 360, (34, 37, 41), -1)

    y_min = max(0, cy - rad)
    y_max = min(fh - 1, cy + rad)
    x_min = max(0, cx - rad)
    x_max = min(fw - 1, cx + rad)
    if y_max > y_min and x_max > x_min:
        yy, xx = np.mgrid[y_min : y_max + 1, x_min : x_max + 1]
        nx = (xx - cx) / float(rad)
        ny = (yy - cy) / float(rad)
        r2 = nx * nx + ny * ny
        inside = r2 <= 1.0
        nz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, r2)))
        lum = np.clip(0.55 * (-0.4 * nx - 0.5 * ny + 0.85 * nz) + 0.44, 0.22, 1.05)

        patch = frame[y_min : y_max + 1, x_min : x_max + 1].astype(np.float32)
        for c in range(3):
            patch[..., c][inside] = np.clip(obj.color_bgr[c] * lum[inside], 0, 255)
        frame[y_min : y_max + 1, x_min : x_max + 1] = patch.astype(np.uint8)

    if 0 <= cx < fw and 0 <= cy - rad < fh:
        cv2.line(frame, (cx, max(0, cy - rad + 2)), (cx + 4, max(0, cy - rad - 9)), (35, 105, 45), 3)

    return (float(x_min), float(max(0, y_min - 8)), float(x_max), float(y_max))


def _belt_speed_profile(scenario: str, t: float) -> float:
    """Return ground-truth conveyor belt speed in meters/second at time t."""
    if scenario == "scenario_1_normal":
        return 0.45 + 0.02 * math.sin(0.8 * t)
    if scenario == "scenario_2_dense_overlap":
        return 0.38
    if scenario == "scenario_3_variable_stop":
        if t < 1.5:
            return 0.15 + (0.45 / 1.5) * t
        if t < 3.5:
            return 0.60
        if t < 4.5:
            return max(0.0, 0.60 * (1.0 - (t - 3.5)))
        if t < 6.5:
            return 0.0
        if t < 8.0:
            return 0.50 * ((t - 6.5) / 1.5)
        return 0.50
    raise ValueError(f"Unknown scenario: {scenario}")


def _build_scenario_objects(scenario: str) -> List[SimObject]:
    """Create deterministic object spawn schedules for each scenario."""
    styles = {
        "cup_white": ((225, 225, 232), (242, 242, 248)),
        "cup_blue": ((195, 130, 70), (225, 175, 120)),
        "orange": ((25, 125, 245), (45, 155, 255)),
        "apple": ((45, 185, 65), (70, 210, 90)),
        "clock_dark": ((35, 40, 48), (245, 245, 248)),
        "clock_blue": ((150, 85, 40), (245, 245, 248)),
    }

    objects: List[SimObject] = []
    if scenario == "scenario_1_normal":
        specs = [
            ("cup", "cup_white", 0.0, 0.44, 1.02, 1.00),
            ("orange", "orange", 1.2, 0.34, 1.00, 1.00),
            ("clock", "clock_dark", 2.4, 0.54, 1.05, 0.96),
            ("cup", "cup_blue", 3.6, 0.38, 0.95, 1.04),
            ("apple", "apple", 4.9, 0.49, 1.08, 1.00),
            ("clock", "clock_blue", 6.2, 0.42, 0.98, 1.00),
            ("orange", "orange", 7.5, 0.56, 1.02, 1.00),
        ]
    elif scenario == "scenario_2_dense_overlap":
        specs = [
            ("cup", "cup_white", 0.0, 0.35, 1.00, 1.00),
            ("orange", "orange", 0.45, 0.46, 1.00, 1.12),
            ("clock", "clock_dark", 0.95, 0.58, 1.00, 0.95),
            ("apple", "apple", 1.50, 0.34, 1.02, 1.08),
            ("cup", "cup_blue", 2.05, 0.49, 0.96, 1.00),
            ("orange", "orange", 2.60, 0.35, 1.05, 1.02),
            ("clock", "clock_blue", 3.15, 0.56, 0.98, 0.96),
            ("cup", "cup_white", 3.70, 0.42, 1.02, 1.05),
            ("apple", "apple", 4.30, 0.58, 1.00, 1.00),
            ("orange", "orange", 4.95, 0.38, 0.95, 1.00),
        ]
    else:  # scenario_3_variable_stop
        specs = [
            ("cup", "cup_white", 0.0, 0.45, 1.02, 1.00),
            ("orange", "orange", 1.1, 0.35, 1.00, 1.00),
            ("clock", "clock_dark", 2.2, 0.54, 1.04, 1.00),
            ("cup", "cup_blue", 3.4, 0.40, 0.96, 1.00),
            ("apple", "apple", 6.6, 0.48, 1.04, 1.00),
            ("clock", "clock_blue", 7.8, 0.36, 1.00, 1.00),
        ]

    for idx, (kind, style_key, spawn_t, ym, scale, spd_f) in enumerate(specs, start=1):
        c1, c2 = styles[style_key]
        objects.append(
            SimObject(
                gt_id=idx,
                kind=kind,
                spawn_time=spawn_t,
                x_m=-0.22,
                y_m=ym,
                scale=scale,
                speed_factor=spd_f,
                color_bgr=c1,
                accent_bgr=c2,
            )
        )
    return objects


def _compute_perspective_homography(
    world_w_px: int,
    world_h_px: int,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Map top-down belt canvas into an off-angle elevated CCTV perspective inside 960x540."""
    src_pts = np.float32([[0, 0], [world_w_px, 0], [world_w_px, world_h_px], [0, world_h_px]])
    dst_pts = np.float32([[92, 130], [out_w - 64, 118], [out_w - 36, 420], [56, 434]])
    return cv2.getPerspectiveTransform(src_pts, dst_pts)


def _transform_points(pts: np.ndarray, homography: np.ndarray) -> np.ndarray:
    pts_reshaped = pts.reshape(-1, 1, 2).astype(np.float32)
    warped = cv2.perspectiveTransform(pts_reshaped, homography)
    return warped.reshape(-1, 2)


def generate_scenario(
    scenario_name: str,
    output_dir: Path,
    gt_dir: Path,
    duration_sec: float = 10.0,
    fps: float = 25.0,
) -> Tuple[Path, Path]:
    """Render one synthetic conveyor scenario video and write its exact ground truth JSON."""
    out_w, out_h = 960, 540
    ppm = 320.0
    world_w_m, world_h_m = 3.0, 0.90
    world_w_px = int(round(world_w_m * ppm))
    world_h_px = int(round(world_h_m * ppm))

    homography = _compute_perspective_homography(world_w_px, world_h_px, out_w, out_h)
    belt_tile = _make_belt_texture_tile(world_w_px, world_h_px, seed=101)

    bg_template = np.full((out_h, out_w, 3), (38, 41, 46), dtype=np.uint8)
    rng = np.random.default_rng(77)
    floor_noise = rng.normal(0, 4, (out_h, out_w, 1)).astype(np.int16)
    bg_template = np.clip(bg_template.astype(np.int16) + floor_noise, 0, 255).astype(np.uint8)
    belt_corners = np.float32([[0, 0], [world_w_px, 0], [world_w_px, world_h_px], [0, world_h_px]])
    warped_corners = _transform_points(belt_corners, homography).astype(np.int32)
    cv2.polylines(bg_template, [warped_corners], isClosed=True, color=(125, 132, 140), thickness=10)

    belt_poly_mask = np.zeros((out_h, out_w), dtype=np.uint8)
    cv2.fillPoly(belt_poly_mask, [warped_corners], 255)
    belt_mask_3 = belt_poly_mask > 0

    line_world_x_px = 1.56 * ppm
    line_pts_w = np.float32([[line_world_x_px, 0], [line_world_x_px, world_h_px]])
    line_pts_img = _transform_points(line_pts_w, homography)

    center_p1 = _transform_points(np.float32([[1.0 * ppm, 0.45 * ppm]]), homography)[0]
    center_p2 = _transform_points(np.float32([[2.0 * ppm, 0.45 * ppm]]), homography)[0]
    effective_ppm = float(np.hypot(*(center_p2 - center_p1)))

    output_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / f"{scenario_name}.mp4"
    gt_path = gt_dir / f"{scenario_name}.json"

    writer = create_video_writer(video_path, fps=fps, frame_size=(out_w, out_h))
    objects = _build_scenario_objects(scenario_name)

    n_frames = int(round(duration_sec * fps))
    dt = 1.0 / fps
    belt_scroll_px = 0.0
    frames_gt: List[Dict] = []
    all_counting_events: List[Dict] = []

    for frame_idx in range(n_frames):
        t = frame_idx * dt
        belt_mps = _belt_speed_profile(scenario_name, t)
        belt_px_per_sec = belt_mps * effective_ppm

        if frame_idx > 0:
            belt_scroll_px = (belt_scroll_px + belt_mps * ppm * dt) % world_w_px
            for obj in objects:
                if obj.active:
                    obj.x_m += belt_mps * obj.speed_factor * dt
                    if obj.x_m > world_w_m + 0.12:
                        obj.active = False

        for obj in objects:
            if not obj.active and not obj.crossed and t >= obj.spawn_time and obj.x_m < 0.0:
                obj.active = True

        shift_mat = np.float32([[1.0, 0.0, belt_scroll_px], [0.0, 1.0, 0.0]])
        world_belt = cv2.warpAffine(
            belt_tile,
            shift_mat,
            (world_w_px, world_h_px),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
        warped_belt = cv2.warpPerspective(world_belt, homography, (out_w, out_h), flags=cv2.INTER_LINEAR)
        frame = bg_template.copy()
        frame[belt_mask_3] = warped_belt[belt_mask_3]

        # Depth-sort active objects by y_m (back to front) so overlaps look physically coherent
        active_objs = sorted((o for o in objects if o.active), key=lambda o: o.y_m)
        frame_objects_gt: List[Dict] = []
        frame_events_gt: List[Dict] = []

        for obj in active_objs:
            center_img = _transform_points(
                np.float32([[obj.x_m * ppm, obj.y_m * ppm]]), homography
            )[0]
            cx_i, cy_i = float(center_img[0]), float(center_img[1])
            if cx_i < -30 or cx_i > out_w + 30:
                continue

            # Subtle perspective size scaling (nearer bottom of belt is slightly larger)
            persp_scale = 0.88 + 0.24 * (obj.y_m / world_h_m)
            ix1, iy1, ix2, iy2 = _draw_3d_object_on_frame(frame, obj, (cx_i, cy_i), persp_scale)

            if not obj.crossed and obj.x_m >= 1.56:
                obj.crossed = True
                evt = {
                    "gt_id": obj.gt_id,
                    "kind": obj.kind,
                    "frame_index": frame_idx,
                    "timestamp_sec": round(t, 4),
                    "position_px": [round(cx_i, 2), round(cy_i, 2)],
                }
                frame_events_gt.append(evt)
                all_counting_events.append(evt)

            if ix2 > ix1 + 6 and iy2 > iy1 + 6:
                obj_mps = belt_mps * obj.speed_factor
                frame_objects_gt.append(
                    {
                        "gt_id": obj.gt_id,
                        "kind": obj.kind,
                        "bbox": [round(ix1, 2), round(iy1, 2), round(ix2, 2), round(iy2, 2)],
                        "center": [round(0.5 * (ix1 + ix2), 2), round(0.5 * (iy1 + iy2), 2)],
                        "speed_mps": round(obj_mps, 4),
                        "speed_px_per_sec": round(obj_mps * effective_ppm, 2),
                    }
                )

        # Overhead factory lighting variation + mild sensor noise
        light_gain = 1.0 + 0.08 * math.sin(0.9 * t)
        frame = np.clip(frame.astype(np.float32) * light_gain, 0, 255)
        sensor_noise = rng.normal(0.0, 2.0, frame.shape).astype(np.float32)
        frame = np.clip(frame + sensor_noise, 0, 255).astype(np.uint8)

        cv2.putText(
            frame,
            f"CAM-SYNTH | {scenario_name.upper()} | t={t:05.2f}s (SYNTHETIC)",
            (14, out_h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (190, 200, 210),
            1,
            cv2.LINE_AA,
        )

        writer.write(frame)
        frames_gt.append(
            {
                "frame_index": frame_idx,
                "timestamp_sec": round(t, 4),
                "belt_speed_mps": round(belt_mps, 4),
                "belt_speed_px_per_sec": round(belt_px_per_sec, 2),
                "objects": frame_objects_gt,
                "counting_events": frame_events_gt,
            }
        )

    writer.release()

    gt_payload = {
        "scenario_name": scenario_name,
        "synthetic": True,
        "disclaimer": "Synthetic test data for development and regression testing; not real industrial camera footage.",
        "fps": fps,
        "duration_sec": duration_sec,
        "frame_size": [out_w, out_h],
        "calibration_pixels_per_meter": round(effective_ppm, 4),
        "counting_line_px": [
            round(float(line_pts_img[0][0]), 2),
            round(float(line_pts_img[0][1]), 2),
            round(float(line_pts_img[1][0]), 2),
            round(float(line_pts_img[1][1]), 2),
        ],
        "counting_line_normalized": [
            round(float(line_pts_img[0][0]) / out_w, 4),
            round(float(line_pts_img[0][1]) / out_h, 4),
            round(float(line_pts_img[1][0]) / out_w, 4),
            round(float(line_pts_img[1][1]) / out_h, 4),
        ],
        "belt_roi_normalized": [0.10, 0.28, 0.80, 0.46],
        "expected_total_passed": len(all_counting_events),
        "counting_events": all_counting_events,
        "frames": frames_gt,
    }

    with gt_path.open("w", encoding="utf-8") as fh:
        json.dump(gt_payload, fh, indent=2)

    logger.info(
        "Generated %s (%d frames, expected_passed=%d, effective_ppm=%.2f)",
        video_path,
        n_frames,
        len(all_counting_events),
        effective_ppm,
    )
    return video_path, gt_path


def generate_all(
    output_dir: Path = PROJECT_ROOT / "data" / "synthetic",
    gt_dir: Path = PROJECT_ROOT / "data" / "ground_truth",
) -> None:
    scenarios = [
        ("scenario_1_normal", 10.0),
        ("scenario_2_dense_overlap", 8.0),
        ("scenario_3_variable_stop", 11.0),
    ]
    for name, dur in scenarios:
        generate_scenario(name, output_dir=output_dir, gt_dir=gt_dir, duration_sec=dur, fps=25.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic conveyor belt test videos and ground truth.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "synthetic")
    parser.add_argument("--gt-dir", type=Path, default=PROJECT_ROOT / "data" / "ground_truth")
    args = parser.parse_args()
    generate_all(output_dir=args.output_dir, gt_dir=args.gt_dir)


if __name__ == "__main__":
    main()
