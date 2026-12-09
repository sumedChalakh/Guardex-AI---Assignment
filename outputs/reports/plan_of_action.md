# Plan of Action — Guardex AI Conveyor Belt Monitoring System

> **Draft Notice:** This document is an engineering draft prepared for review and adaptation into your own words before submission.

## 1. Problem Breakdown

The goal is to build a real-time computer vision system that monitors an industrial conveyor belt and produces three independent, physically grounded measurements:

1. **Object Throughput (Count):** Total number of distinct items crossing a configurable virtual line.
2. **Individual Object Speed:** Velocity of each tracked item in physical units ($\text{m/s}$ and $\text{m/min}$) when calibrated, or pixel units ($\text{px/s}$) when uncalibrated.
3. **Independent Conveyor Belt Speed:** Surface speed of the belt itself, measured directly from exposed belt texture rather than copied from object velocities.

## 2. System Architecture

The system is structured as a modular Python pipeline separating perception, tracking, geometry/counting, motion estimation, calibration, and visualization:

- **Detection (`src/detection/`):** Ultralytics `yolo11n.pt` (nano model) selected for real-time throughput on a 6 GB RTX 3050 Laptop GPU, with automatic CUDA detection and CPU fallback. Target and excluded classes (e.g., excluding `person`) are configurable in `config/settings.yaml`.
- **Tracking (`src/tracking/`):** ByteTrack (`BYTETracker`) maintains persistent object IDs across partial occlusions and temporary detection drops using two-stage high/low confidence matching and Kalman motion prediction, with a lightweight IoU+velocity fallback for isolated testing.
- **Counting (`src/counting/`):** Decoupled `ObjectCounter` evaluates signed perpendicular distance from object bounding-box centers to an arbitrary line segment. A configurable hysteresis deadband (`hysteresis_pixels`) prevents oscillation double-counts, while a `counted_ids` set guarantees each tracked object is counted at most once across both forward and reverse crossing modes.
- **Object Speed (`src/motion/object_speed.py`):** Stores timestamped rolling center histories per track ID, computes `displacement / actual_elapsed_time` (never assuming constant FPS), applies EMA smoothing, resets cleanly after long tracking gaps, rejects implausible jump outliers, and detects stopped items.
- **Independent Belt Speed (`src/motion/belt_speed.py`, `src/motion/optical_flow.py`):** Estimates belt motion inside a configurable belt-only ROI after **masking out all detected and tracked object bounding boxes** (plus a safety margin). Supports:
  - **Lucas-Kanade sparse optical flow** (Shi-Tomasi corners + forward-backward consistency check + MAD outlier filtering) as default.
  - **Farneback dense optical flow** as an alternative.
  - **Marker/phase-correlation mode** for low-texture belts with periodic cleats or painted fiducial markers.
  - Illumination normalization (mean brightness alignment + CLAHE) to resist lighting shifts, texture variance checks, and explicit `UNRELIABLE` reporting whenever features or inliers are insufficient.
- **Spatial Calibration (`src/calibration/`):** Supports `manual` (`pixels_per_meter` or `meters_per_pixel`), `reference` (two image points + `known_distance_meters`), and `uncalibrated` modes. Physical units ($\text{m/s}$, $\text{m/min}$) are strictly withheld unless calibrated.
- **Dashboard & Pipeline (`src/pipeline/`, `src/dashboard/`, `app.py`):** Real-time video reader with threaded camera buffering, graceful EOF/disconnect handling, FPS/latency instrumentation, and a Streamlit industrial monitoring UI.

## 3. Verification & Evaluation Plan

1. **Synthetic Data & Ground Truth (`scripts/generate_synthetic_data.py`):** Perspective-warped CCTV simulations (normal flow, dense/overlapping flow, variable speed with stops and restarts) with exact per-frame world-to-pixel ground truth.
2. **Unit & Integration Tests (`tests/`):** Pytest suite covering counting, hysteresis, speed math, calibration validation, belt-vs-object independence, failure handling, and CPU fallback.
3. **Quantitative Benchmark (`scripts/benchmark.py`):** Measures actual counting accuracy, object speed MAE, belt speed MAE, reliability rate, FPS, and inference latency against synthetic ground truth.
