"""Run actual evaluation & benchmark across synthetic scenarios and write a report."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import ScenarioEvaluationReport, evaluate_scenario
from src.utils.logger import get_system_environment_info, setup_logger

logger = setup_logger("guardex.benchmark")


def run_all_benchmarks(
    synthetic_dir: Path,
    gt_dir: Path,
    report_path: Path,
    device_override: str | None = None,
    belt_method: str | None = None,
) -> List[ScenarioEvaluationReport]:
    scenarios = [
        "scenario_1_normal",
        "scenario_2_dense_overlap",
        "scenario_3_variable_stop",
    ]
    reports: List[ScenarioEvaluationReport] = []

    for name in scenarios:
        video_path = synthetic_dir / f"{name}.mp4"
        gt_path = gt_dir / f"{name}.json"
        if not video_path.exists() or not gt_path.exists():
            logger.warning("Skipping missing scenario %s", name)
            continue

        rep = evaluate_scenario(
            video_path=video_path,
            ground_truth_path=gt_path,
            settings_path=PROJECT_ROOT / "config" / "settings.yaml",
            device_override=device_override,
            belt_method_override=belt_method,
        )
        reports.append(rep)
        logger.info("Evaluated %s: %s", name, rep)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    env_info = get_system_environment_info(PROJECT_ROOT)

    lines = [
        "# Guardex AI — Evaluation & Benchmark Report",
        "",
        "> **Note:** Metrics below were computed by running the full CV pipeline on deterministic **synthetic** CCTV scenarios (`data/synthetic/`). Synthetic benchmarks measure pipeline regression and calibration consistency, not real factory camera accuracy.",
        "",
        "## System Environment",
        "",
        f"- **OS:** {env_info['os']}",
        f"- **Python:** {env_info['python_version']}",
        f"- **PyTorch:** {env_info.get('torch_version', 'N/A')}",
        f"- **CUDA Available:** {env_info['cuda_available']}",
        f"- **GPU:** {env_info.get('gpu_name') or 'CPU only'} ({env_info.get('gpu_vram_gb') or 0} GB VRAM)",
        f"- **System RAM:** {env_info['ram_total_gb']} GB",
        "",
        "## Synthetic Scenario Results",
        "",
        "> **Metric Definitions:** `Count Acc (%)` measures total throughput accuracy (`pred_total_passed` vs `gt_total_passed`); `Event Δf / Δt` measures 1-to-1 crossing timing alignment; `ID Sw` measures ground-truth identity switches; `Proc FPS` is full pipeline throughput; `Inf FPS` is pure detector throughput (`1000 / Inf ms`).",
        "",
        "| Scenario | Device | Frames | GT/Pred Passed | Count Acc (%) | Event Δf / Δt | GT/Pred IDs (Sw) | Obj MAE (m/s) | Belt MAE (m/s) | Belt Rel (%) | Proc FPS | Inf FPS | Inf (ms) | Total (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reports:
        obj_mae = f"{r.object_speed_mae_mps:.4f}" if r.object_speed_mae_mps is not None else "N/A"
        belt_mae = f"{r.belt_speed_mae_mps:.4f}" if r.belt_speed_mae_mps is not None else "N/A"
        ev_err = (
            f"{r.mean_crossing_frame_error:.1f}f / {r.mean_crossing_time_error_sec:.3f}s"
            if r.mean_crossing_frame_error is not None and r.mean_crossing_time_error_sec is not None
            else "N/A"
        )
        lines.append(
            f"| `{r.scenario_name}` | `{r.device}` | {r.frames_processed} | {r.gt_total_passed}/{r.pred_total_passed} | "
            f"{r.counting_accuracy_pct:.2f}% | {ev_err} | {r.gt_unique_objects}/{r.pred_unique_track_ids} ({r.id_switches}) | "
            f"{obj_mae} | {belt_mae} | {r.belt_speed_reliable_rate_pct:.1f}% | "
            f"{r.avg_processing_fps:.2f} | {r.avg_inference_fps:.2f} | "
            f"{r.avg_inference_latency_ms:.2f} | {r.avg_total_latency_ms:.2f} |"
        )

    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")

    json_path = report_path.with_suffix(".json")
    json_path.write_text(
        json.dumps({"environment": env_info, "scenarios": [asdict(r) for r in reports]}, indent=2),
        encoding="utf-8",
    )
    logger.info("Saved evaluation report to %s and %s", report_path, json_path)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Guardex AI pipeline against synthetic ground truth.")
    parser.add_argument("--synthetic-dir", type=Path, default=PROJECT_ROOT / "data" / "synthetic")
    parser.add_argument("--gt-dir", type=Path, default=PROJECT_ROOT / "data" / "ground_truth")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "outputs" / "reports" / "evaluation_report.md")
    parser.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"])
    parser.add_argument("--belt-method", default=None, choices=["lucas_kanade", "farneback", "marker"])
    args = parser.parse_args()

    run_all_benchmarks(
        synthetic_dir=args.synthetic_dir,
        gt_dir=args.gt_dir,
        report_path=args.report,
        device_override=args.device,
        belt_method=args.belt_method,
    )


if __name__ == "__main__":
    main()
