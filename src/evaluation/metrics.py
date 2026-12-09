"""Evaluation module comparing pipeline predictions against synthetic ground truth."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.calibration.calibrator import Calibrator
from src.pipeline.video_processor import VideoProcessor
from src.utils.logger import load_yaml_config
from src.utils.video_utils import VideoSource


@dataclass
class ScenarioEvaluationReport:
    """Quantitative evaluation metrics computed from an actual pipeline run."""

    scenario_name: str
    frames_processed: int
    gt_total_passed: int
    pred_total_passed: int
    counting_accuracy_pct: float
    counting_abs_error: int
    matched_crossing_events: int
    mean_crossing_frame_error: Optional[float]
    mean_crossing_time_error_sec: Optional[float]
    gt_unique_objects: int
    pred_unique_track_ids: int
    id_switches: int
    object_speed_mae_mps: Optional[float]
    object_speed_samples: int
    belt_speed_mae_mps: Optional[float]
    belt_speed_reliable_rate_pct: float
    avg_processing_fps: float
    avg_inference_fps: float
    avg_inference_latency_ms: float
    avg_total_latency_ms: float
    device: str


def _center_distance(c1: Sequence[float], c2: Sequence[float]) -> float:
    return math.hypot(float(c1[0]) - float(c2[0]), float(c1[1]) - float(c2[1]))


def _match_crossing_events(
    gt_events: Sequence[Dict],
    pred_events: Sequence[Dict],
    max_time_diff_sec: float = 1.0,
) -> Tuple[int, Optional[float], Optional[float]]:
    """Greedily match predicted crossing events 1-to-1 against GT crossing events."""
    if not gt_events or not pred_events:
        return 0, None, None

    pairs: List[Tuple[float, int, int]] = []
    for gi, ge in enumerate(gt_events):
        gt_t = float(ge["timestamp_sec"])
        for pi, pe in enumerate(pred_events):
            dt = abs(float(pe["timestamp_sec"]) - gt_t)
            if dt <= max_time_diff_sec:
                pairs.append((dt, gi, pi))

    pairs.sort(key=lambda item: item[0])
    used_gt: Set[int] = set()
    used_pred: Set[int] = set()
    frame_errs: List[float] = []
    time_errs: List[float] = []

    for dt, gi, pi in pairs:
        if gi in used_gt or pi in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
        frame_errs.append(abs(int(pred_events[pi]["frame_index"]) - int(gt_events[gi]["frame_index"])))
        time_errs.append(dt)

    if not frame_errs:
        return 0, None, None
    return (
        len(frame_errs),
        round(float(np.mean(frame_errs)), 2),
        round(float(np.mean(time_errs)), 4),
    )


def evaluate_scenario(
    video_path: str | Path,
    ground_truth_path: str | Path,
    settings_path: str | Path = "config/settings.yaml",
    device_override: Optional[str] = None,
    belt_method_override: Optional[str] = None,
) -> ScenarioEvaluationReport:
    """Run the real CV pipeline on a synthetic scenario and compute metrics vs ground truth."""
    with Path(ground_truth_path).open("r", encoding="utf-8") as fh:
        gt = json.load(fh)

    settings = load_yaml_config(settings_path)
    if device_override is not None:
        settings.setdefault("system", {})["device"] = device_override
    if belt_method_override is not None:
        settings.setdefault("belt_speed", {})["method"] = belt_method_override

    if "counting_line_normalized" in gt:
        settings.setdefault("counting", {})["line_normalized"] = gt["counting_line_normalized"]
    if "belt_roi_normalized" in gt:
        settings.setdefault("belt_speed", {})["roi_normalized"] = gt["belt_roi_normalized"]

    ppm = float(gt.get("calibration_pixels_per_meter", 320.0))
    calibrator = Calibrator.from_manual(pixels_per_meter=ppm, camera_note=f"GT {gt.get('scenario_name', '')}")
    frame_w, frame_h = [int(v) for v in gt.get("frame_size", [960, 540])]

    processor = VideoProcessor(
        settings=settings,
        calibrator=calibrator,
        frame_size=(frame_w, frame_h),
    )

    gt_frames = {int(f["frame_index"]): f for f in gt.get("frames", [])}

    obj_speed_errors: List[float] = []
    belt_speed_errors: List[float] = []
    belt_reliable_count = 0
    belt_eval_count = 0
    fps_values: List[float] = []
    inf_latencies: List[float] = []
    tot_latencies: List[float] = []
    pred_crossing_events: List[Dict] = []
    pred_unique_track_ids: Set[int] = set()
    gt_unique_objects: Set[int] = set()
    last_matched_tid_by_gt: Dict[int, int] = {}
    id_switches = 0
    last_total_passed = 0
    last_device = "cpu"
    frames_processed = 0

    with VideoSource(video_path, target_size=(frame_w, frame_h)) as source:
        if not source.is_opened:
            raise RuntimeError(f"Failed to open evaluation video: {video_path}")

        while True:
            pkt = source.read()
            if pkt is None:
                break

            res = processor.process_frame(pkt.frame, pkt.frame_index, pkt.timestamp_sec)
            frames_processed += 1
            last_total_passed = res.total_passed
            last_device = res.device
            fps_values.append(res.processing_fps)
            inf_latencies.append(res.inference_latency_ms)
            tot_latencies.append(res.total_latency_ms)

            for tr in res.tracks:
                pred_unique_track_ids.add(tr.track_id)

            for ev in res.new_counting_events:
                pred_crossing_events.append(
                    {
                        "track_id": ev.track_id,
                        "frame_index": ev.frame_index,
                        "timestamp_sec": ev.timestamp_sec,
                    }
                )

            gt_f = gt_frames.get(pkt.frame_index)
            if gt_f is None:
                continue

            if pkt.frame_index > 0:
                belt_eval_count += 1
                if res.belt_speed.is_reliable and res.belt_speed.speed_mps is not None:
                    belt_reliable_count += 1
                    gt_belt_mps = float(gt_f["belt_speed_mps"])
                    belt_speed_errors.append(abs(res.belt_speed.speed_mps - gt_belt_mps))

            gt_objs = gt_f.get("objects", [])
            for go in gt_objs:
                gt_unique_objects.add(int(go["gt_id"]))

            # Track-to-GT 1-to-1 nearest matching for speed MAE and ID-switch tracking
            if gt_objs and res.tracks:
                match_pairs: List[Tuple[float, int, object]] = []
                for go in gt_objs:
                    gid = int(go["gt_id"])
                    for tr in res.tracks:
                        dist = _center_distance(tr.center, go["center"])
                        if dist <= 75.0:
                            match_pairs.append((dist, gid, tr))
                match_pairs.sort(key=lambda item: item[0])
                matched_gids: Set[int] = set()
                matched_tids: Set[int] = set()
                for dist, gid, tr in match_pairs:
                    if gid in matched_gids or tr.track_id in matched_tids:
                        continue
                    matched_gids.add(gid)
                    matched_tids.add(tr.track_id)
                    prev_tid = last_matched_tid_by_gt.get(gid)
                    if prev_tid is not None and prev_tid != tr.track_id:
                        id_switches += 1
                    last_matched_tid_by_gt[gid] = tr.track_id

                    est = res.object_speeds.get(tr.track_id)
                    if est is not None and est.is_stable and est.speed_mps is not None:
                        go_spd = float(next(o["speed_mps"] for o in gt_objs if int(o["gt_id"]) == gid))
                        obj_speed_errors.append(abs(est.speed_mps - go_spd))

    gt_total_passed = int(gt.get("expected_total_passed", 0))
    abs_err = abs(last_total_passed - gt_total_passed)
    if gt_total_passed > 0:
        counting_acc = max(0.0, (1.0 - abs_err / gt_total_passed) * 100.0)
    else:
        counting_acc = 100.0 if last_total_passed == 0 else 0.0

    matched_events, mean_frame_err, mean_time_err = _match_crossing_events(
        gt.get("counting_events", []),
        pred_crossing_events,
    )

    avg_inf_ms = float(np.mean(inf_latencies)) if inf_latencies else 0.0
    avg_inf_fps = (1000.0 / avg_inf_ms) if avg_inf_ms > 0.0 else 0.0

    return ScenarioEvaluationReport(
        scenario_name=str(gt.get("scenario_name", Path(video_path).stem)),
        frames_processed=frames_processed,
        gt_total_passed=gt_total_passed,
        pred_total_passed=last_total_passed,
        counting_accuracy_pct=round(counting_acc, 2),
        counting_abs_error=abs_err,
        matched_crossing_events=matched_events,
        mean_crossing_frame_error=mean_frame_err,
        mean_crossing_time_error_sec=mean_time_err,
        gt_unique_objects=len(gt_unique_objects),
        pred_unique_track_ids=len(pred_unique_track_ids),
        id_switches=id_switches,
        object_speed_mae_mps=round(float(np.mean(obj_speed_errors)), 4) if obj_speed_errors else None,
        object_speed_samples=len(obj_speed_errors),
        belt_speed_mae_mps=round(float(np.mean(belt_speed_errors)), 4) if belt_speed_errors else None,
        belt_speed_reliable_rate_pct=round(
            (belt_reliable_count / max(1, belt_eval_count)) * 100.0, 2
        ),
        avg_processing_fps=round(float(np.mean(fps_values)) if fps_values else 0.0, 2),
        avg_inference_fps=round(avg_inf_fps, 2),
        avg_inference_latency_ms=round(avg_inf_ms, 2),
        avg_total_latency_ms=round(float(np.mean(tot_latencies)) if tot_latencies else 0.0, 2),
        device=last_device,
    )
