# Guardex AI — Evaluation & Benchmark Report

> **Note:** Metrics below were computed by running the full CV pipeline on deterministic **synthetic** CCTV scenarios (`data/synthetic/`). Synthetic benchmarks measure pipeline regression and calibration consistency, not real factory camera accuracy.

## System Environment

- **OS:** Windows 11
- **Python:** 3.12.4
- **PyTorch:** 2.6.0+cu124
- **CUDA Available:** True
- **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (6.0 GB VRAM)
- **System RAM:** 15.7 GB

## Synthetic Scenario Results

> **Metric Definitions:** `Count Acc (%)` measures total throughput accuracy (`pred_total_passed` vs `gt_total_passed`); `Event Δf / Δt` measures 1-to-1 crossing timing alignment; `ID Sw` measures ground-truth identity switches; `Proc FPS` is full pipeline throughput; `Inf FPS` is pure detector throughput (`1000 / Inf ms`).

| Scenario | Device | Frames | GT/Pred Passed | Count Acc (%) | Event Δf / Δt | GT/Pred IDs (Sw) | Obj MAE (m/s) | Belt MAE (m/s) | Belt Rel (%) | Proc FPS | Inf FPS | Inf (ms) | Total (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scenario_1_normal` | `cuda:0` | 250 | 5/5 | 100.00% | 1.4f / 0.056s | 7/7 (0) | 0.0046 | 0.0037 | 100.0% | 13.14 | 17.42 | 57.42 | 74.92 |
| `scenario_2_dense_overlap` | `cuda:0` | 200 | 6/6 | 100.00% | 1.5f / 0.060s | 10/10 (0) | 0.0047 | 0.0031 | 100.0% | 13.33 | 17.42 | 57.41 | 75.64 |
| `scenario_3_variable_stop` | `cuda:0` | 275 | 5/5 | 100.00% | 1.8f / 0.072s | 6/6 (0) | 0.0240 | 0.0147 | 100.0% | 13.31 | 16.92 | 59.11 | 77.04 |
