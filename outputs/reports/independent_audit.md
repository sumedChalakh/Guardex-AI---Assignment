# Guardex AI — Independent Engineering Audit & Validation Report

**Audit Date:** 2026-12-09  
**Auditor Role:** Independent Senior Computer Vision Engineer  
**Scope:** End-to-end audit of codebase, benchmark integrity, detection/tracking, speed/calibration math, real-world readiness, performance/memory, and demo deliverables (no source files modified during audit).

---

## 1. Verified Functionality

Inspection of the codebase and independent execution confirm the following modules genuinely execute real computer vision algorithms without mocked detections or fabricated metrics:

- **Detection (`src/detection/detector.py`, `src/detection/model_loader.py`):** Loads official Ultralytics `models/yolo11n.pt` (80 COCO classes), resolves `cuda:0` (`NVIDIA GeForce RTX 3050 6GB Laptop GPU`) with verified automatic `cpu` fallback, and executes live `model.predict()` per frame.
- **Tracking (`src/tracking/object_tracker.py`):** Uses Ultralytics `BYTETracker` with Kalman prediction and two-stage association, returning persistent track IDs (`tracker_type: bytetrack`).
- **Counting (`src/counting/object_counter.py`):** Decoupled geometric line-crossing logic using signed perpendicular distance, finite segment span checks, `hysteresis_pixels=12.0` deadband, `counted_ids` set, and configurable direction (`both`, `positive`, `negative`).
- **Individual Object Speed (`src/motion/object_speed.py`):** Computes `displacement / actual_elapsed_time` over a rolling timestamped history (`0.75 s`), applies EMA smoothing (`alpha=0.35`), resets on tracking gaps (`>0.5 s`), detects stopped objects, and withholds `m/s` / `m/min` when uncalibrated.
- **Independent Belt Speed (`src/motion/belt_speed.py`, `src/motion/optical_flow.py`):** Computes Lucas-Kanade sparse flow (forward-backward checked + MAD outlier filtering), Farneback dense flow, or Marker phase correlation strictly inside `roi_normalized` after masking out all tracked and detected object bounding boxes (`bbox_exclusion_margin_px=10`). Aligns ROI brightness + applies CLAHE, detects belt stops, and reports `UNRELIABLE` on uniform/low-texture surfaces (`min_texture_variance=18.0`) or occluded ROIs.
- **Spatial Calibration (`src/calibration/calibrator.py`):** Supports `manual`, `reference`, and `uncalibrated` modes with validation guards.

---

## 2. Benchmark Methodology & Ground-Truth Integrity Audit

### What `scripts/benchmark.py` and `src/evaluation/metrics.py` Verify
1. **No Ground-Truth Leakage into Predictions:** `VideoProcessor` receives only raw video frames and timestamps from `VideoSource`. `gt["frames"]` (object IDs, bounding boxes, centers, speeds, and counting events) are read solely inside `evaluate_scenario()` *after* `process_frame()` returns to compute error metrics.
2. **Real Inference & Optical Flow:** Verified via live logs, per-stage latency profiling, and CUDA VRAM allocations (`85.9 MB` peak) that YOLO11n, ByteTrack, and Lucas-Kanade optical flow actually execute on every frame.
3. **No Hardcoded Metrics:** `evaluation_report.md` and `evaluation_report.json` are generated dynamically from `ScenarioEvaluationReport` computed over all frames.

### What "100% Counting Accuracy" Actually Proves (Audited Separately)
`metrics.py` defines `counting_accuracy_pct` strictly as `1 - |pred_total_passed - gt_total_passed| / gt_total_passed`. By itself, that metric proves **correct total count only** (not event timing or ID consistency).

An independent per-event audit script was executed across all 3 scenarios to check individual crossing alignment and track ID stability:

| Scenario | GT Crossing Events `(id, frame, t, kind)` | Predicted Crossing Events `(tid, frame, t, cls)` | Event Timing Delta | Unique Track IDs Issued |
|---|---|---|---|---|
| `scenario_1_normal` (7 spawned, 5 cross) | `(1, 97, 3.88s, cup)`, `(2, 128, 5.12s, orange)`, `(3, 165, 6.60s, clock)`, `(4, 188, 7.52s, cup)`, `(5, 224, 8.96s, apple)` | `(1, 97, 3.88s, cup)`, `(2, 130, 5.20s, orange)`, `(3, 167, 6.68s, clock)`, `(4, 189, 7.56s, cup)`, `(5, 226, 9.04s, sports ball)` | `+0` to `+2` frames (`+0.00s..+0.08s` hysteresis) | `8` IDs `[1,2,3,4,5,18,19,25]` (1 churn on entry) |
| `scenario_2_dense_overlap` (10 spawned, 6 cross) | `(2, 117, 4.68s, orange)`, `(1, 118, 4.72s, cup)`, `(4, 147, 5.88s, apple)`, `(3, 148, 5.92s, clock)`, `(5, 170, 6.80s, cup)`, `(6, 180, 7.20s, orange)` | `(1, 118, 4.72s, cup)`, `(3, 119, 4.76s, orange)`, `(7, 149, 5.96s, apple)`, `(4, 150, 6.00s, clock)`, `(8, 170, 6.80s, cup)`, `(9, 183, 7.32s, orange)` | `+0` to `+3` frames (`+0.00s..+0.12s`) | `10` IDs `[1,3,4,7,8,9,10,11,12,13]` |
| `scenario_3_variable_stop` (6 spawned, 5 cross) | `(1, 88, 3.52s, cup)`, `(2, 180, 7.20s, orange)`, `(3, 217, 8.68s, clock)`, `(4, 253, 10.12s, cup)`, `(5, 270, 10.80s, apple)` | `(1, 89, 3.56s, cup)`, `(2, 184, 7.36s, orange)`, `(3, 219, 8.76s, clock)`, `(4, 253, 10.12s, cup)`, `(11, 272, 10.88s, sports ball)` | `+0` to `+4` frames (`+0.00s..+0.16s`) | `10` IDs `[1,2,3,4,11,12,16,18,21,22]` (ID churn on entry/stop) |

- **Total Count:** Verified **100% (`5/5`, `6/6`, `5/5`)**.
- **Individual Crossing Events:** Verified **1-to-1 temporal alignment** within `0–4 frames` (expected hysteresis clearance delay).
- **Object Identity Association:** **Partial**, not 100% 1-to-1 across the entire lifetime (`8` IDs for `7` objects in S1; `10` IDs for `6` objects in S3) due to brief entry-edge detection flicker before tracks stabilize, and `metrics.py` does not currently compute MOTA/IDF1/ID-switch metrics.

---

## 3. Possible Data Leakage & Evaluation Caveats

- **No Target Leakage:** Per-frame ground truth is strictly isolated from `VideoProcessor`.
- **Geometry Injection Caveat (`src/evaluation/metrics.py` lines 60–66):** `evaluate_scenario()` overrides `settings.yaml` and `calibration.yaml` with `counting_line_normalized`, `belt_roi_normalized`, and `calibration_pixels_per_meter` from the scenario's ground-truth JSON. While camera geometry and calibration are legitimate setup inputs (not target labels), this means `evaluation_report.md` does not independently test whether `config/calibration.yaml` itself is accurate if edited separately.

---

## 4. Independent Test & Benchmark Results

All checks were independently re-executed on **2026-12-09**:

- **Unit & Integration Suite (`pytest tests -v`):** **`21 passed in 10.87s`** (0 failed, 0 skipped).
- **Streamlit Dashboard (`AppTest.from_file('app.py').run()`):** **`Streamlit AppTest OK`** (0 exceptions).
- **GPU & CPU Benchmarks (Independent Rerun):**

| Run | Device | Frames | Count | Obj Speed MAE | Belt Speed MAE | Belt Reliable | End-to-End FPS | Inference Latency | Total Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scenario_1_normal` (Pass 1) | `cuda:0` | 250 | 5/5 | 0.0173 m/s | 0.0025 m/s | 100.0% | 10.39 | 57.00 ms | 95.25 ms |
| `scenario_1_normal` (Pass 2) | `cuda:0` | 250 | 5/5 | 0.0173 m/s | 0.0025 m/s | 100.0% | 10.89 | 53.69 ms | 92.26 ms |
| `scenario_2_dense_overlap` | `cuda:0` | 200 | 6/6 | 0.0156 m/s | 0.0016 m/s | 100.0% | 11.34 | 52.60 ms | 89.30 ms |
| `scenario_3_variable_stop` | `cuda:0` | 275 | 5/5 | 0.0601 m/s | 0.0139 m/s | 100.0% | 11.44 | 51.12 ms | 87.56 ms |
| `scenario_1_normal` (CPU) | `cpu` | 250 | 5/5 | 0.0173 m/s | 0.0025 m/s | 100.0% | 6.22 | 171.22 ms | 202.05 ms |

> **FPS Variance Observation:** Earlier benchmark runs achieved `31.92–32.36 FPS` (`16.81–17.27 ms` inference), whereas the independent rerun observed `10.39–11.44 FPS` (`51–57 ms` inference, and CPU `6.22 FPS` vs `10.84 FPS` earlier), consistent with laptop GPU/CPU power-profile or thermal throttling (`11W / 60W` P3 state). Deterministic accuracy metrics (`100%` count, MAE) remained identical.

- **Memory & VRAM Profile (Two Consecutive GPU Passes):**
  - Process RSS RAM: `1233.2 MB` (Pass 1) → `1237.3 MB` (Pass 2) — stable (`+4.1 MB`).
  - CUDA VRAM: `41.9 MB` → `51.7 MB` allocated, **`85.9 MB` peak** out of `6144 MB` (no VRAM leak).

---

## 5. Real-World Validation & Limitations

1. **No Real Camera Footage Tested (CRITICAL DEPLOYMENT GAP):** `data/samples/` contains only `.gitkeep`. Neither real factory conveyor video nor a physical webcam was tested. All quantitative accuracy metrics reflect **synthetic** CCTV simulations only and do not prove real-world accuracy.
   - **How to record and test real footage:**
     1. Record a stationary 15–30 s MP4/AVI clip of a textured conveyor with known physical reference distance (e.g., a 0.5 m or 1.0 m ruler/marker on the belt).
     2. Measure two reference points in `config/calibration.yaml` (`mode: "reference"`) and adjust `counting.line_normalized` and `belt_speed.roi_normalized` in `config/settings.yaml`.
     3. Run headless verification:
        `.venv\Scripts\python.exe main.py --source path\to\real_belt.mp4 --output outputs\videos\real_test.mp4`
     4. Or test live webcam (with operator/camera permission):
        `.venv\Scripts\python.exe main.py --source 0 --show` or select **Webcam** in `run.bat`.
2. **Perspective Distortion vs. Single-Scale Calibration:** The demo perspective warp narrows the top rail by `~7.4%` (`804 px` top vs `868 px` bottom; `278.29 px/m` centerline). Single-scale calibration is **sufficient for this mild demo tilt** (~2–4% lane error, contributing to `0.0173 m/s` MAE), **but insufficient for steep off-angle CCTV views** where perspective foreshortening exceeds ~10–15% or objects travel along the camera depth axis.
3. **COCO-80 Class Scope:** Pretrained `yolo11n.pt` only recognizes COCO classes (in synthetic tests, green `apple` spheres frequently flickered to `sports ball` `108` vs `13` frames, and 1 frame predicted `vase`). Generic factory cartons, unpainted metal parts, or pouches require fine-tuned YOLO weights.
4. **Belt Texture & Axis Assumption:** Optical flow requires visible belt texture (`texture_variance >= 18.0`); uniform belts report `UNRELIABLE`. Additionally, `config/settings.yaml` defaults `belt_axis: [1.0, 0.0]`, which assumes horizontal belt travel in the image.

---

## 6. Performance Bottlenecks

Per-stage profiling on `scenario_3_variable_stop` revealed:

| Stage | Mean Latency | P95 Latency | Notes |
|---|---:|---:|---|
| `detector` (YOLO11n) | `59.50 ms` | `84.99 ms` | Thermal/power-state dependent (`16.8 ms` unthrottled) |
| **`belt_speed` (Lucas-Kanade)** | **`37.85 ms`** | **`49.87 ms`** | **Major CPU bottleneck:** allocates CLAHE & runs full-res `goodFeaturesToTrack` + 2× `calcOpticalFlowPyrLK` on `768×248` ROI every frame |
| `overlay` (`render_overlay`) | `7.10 ms` | `10.32 ms` | Copies full frame twice (`canvas = frame.copy()` + `overlay = canvas.copy()`) |
| `tracker` (ByteTrack) | `3.14 ms` | `5.24 ms` | Efficient |
| `obj_speed` | `0.15 ms` | `0.24 ms` | Negligible |
| `counter` | `0.04 ms` | `0.08 ms` | Negligible |

---

## 7. Bugs & Issues Found (Classified by Severity)

### CRITICAL
- **C1 — Zero Real-World Camera/Video Validation (`data/samples/`):** System has only been validated on synthetic footage; real-world illumination, motion blur, specular reflections, and non-COCO cargo remain untested.

### HIGH
- **H1 — Optical Flow CPU Bottleneck (`src/motion/optical_flow.py`, `src/motion/belt_speed.py`):** `belt_speed` consumes `37.85 ms/frame` (~35–45% of total frame time) because `cv2.createCLAHE()` is instantiated every frame, CLAHE runs twice on both `prev_roi` and `curr_roi` at full `768×248` resolution, and LK tracks `180` corners at full resolution. This prevents sustaining >30 FPS end-to-end when CPU is loaded.
- **H2 — Unbounded Session-State Growth & Model Reloading in Dashboard (`app.py` lines 192–290):** `st.session_state["history_rows"]`, `object_speed_rows`, and `counting_events` are appended without bound on continuous streams (long-run RAM leak), and `VideoProcessor` reloads `yolo11n.pt` on every `Start` click instead of caching the model resource.

### MEDIUM
- **M1 — `inference_stride > 1` Corrupts Speed & Belt Masking (`src/pipeline/video_processor.py` lines 239–259):** When `inference_stride` is set to `2..4` (exposed in the Streamlit sidebar), skipped frames reuse stale `self._last_tracks` coordinates while advancing `timestamp_sec`, causing `ObjectSpeedEstimator` to see `dx = 0` and `BeltSpeedEstimator` to mask outdated bounding-box positions.
- **M2 — Object Speed Deceleration/Stop Lag (`src/motion/object_speed.py` lines 113–145):** `history_window_seconds=0.75` plus `smoothing_alpha=0.35` introduces a **~0.62 s stop-detection lag** in `scenario_3_variable_stop` (belt detects stop in `0.22 s`, while objects still report `0.24 m/s` at `t=4.52s` and `0.05 m/s` at `t=4.92s`), inflating `scenario_3` Object Speed MAE to `0.0601 m/s` (3.5× higher than steady operation).
- **M3 — Misleading Metric Name `avg_detection_fps` (`src/evaluation/metrics.py` line 33 & 147):** Stores `res.processing_fps` (end-to-end pipeline FPS) under the field `avg_detection_fps` without reporting pure inference FPS (`1000 / avg_inference_latency_ms`) separately.
- **M4 — Horizontal `belt_axis: [1.0, 0.0]` Default (`config/settings.yaml` line 82):** Projects belt optical flow onto the horizontal axis; angled/vertical conveyors will under-report speed unless reconfigured to `null` or the true belt unit vector.
- **M5 — Single-Scale Planar Calibration Assumption (`src/calibration/calibrator.py`):** Accurate for mild CCTV tilt (~7% width change), but insufficient for steep perspective cameras.

### LOW
- **L1 — Stale EMA Carry-Over After Unreliable Belt Frames (`src/motion/belt_speed.py`):** `_smoothed_px_per_sec` is not cleared after prolonged `is_reliable=False` periods.
- **L2 — Adjacent Label Overlap in `render_overlay` (`src/pipeline/video_processor.py` lines 406–420):** Observed in `guardex_demo.mp4` frame 249 (`#5 sports ball` label partially overlaps `#3 clock` label when items are horizontally adjacent).
- **L3 — Entry-Edge Track ID Churn & No ID-Switch Metric (`src/evaluation/metrics.py`):** ByteTrack allocates transient unconfirmed IDs on partial entry (`8` IDs for `7` items in S1; `10` IDs for `6` items in S3), and `metrics.py` does not report MOTA/ID-switches.
- **L4 — Unsanitized Uploaded Filename (`app.py` line 66):** `tmp_path = tmp_dir / uploaded.name` should use `Path(uploaded.name).name`.

---

## 8. Recommended Fixes (Prioritized)

1. **`src/motion/optical_flow.py` & `src/motion/belt_speed.py` (Fix H1, L1):** Downscale belt ROI + mask by `0.5x` before corner detection & LK flow (multiplying displacement by `2.0`), reuse a cached `CLAHE` instance, cache normalized `prev_norm` between consecutive frames, and reset `_smoothed_px_per_sec` after `>0.5 s` of consecutive unreliable frames.
2. **`app.py` (Fix H2, L4):** Cache `load_yolo_model` with `@st.cache_resource`, cap `history_rows` / `object_speed_rows` / `counting_events` lists to rolling windows (e.g., last 500/1000 rows), throttle UI chart/table refreshes to ~5 Hz, and sanitize `Path(uploaded.name).name`.
3. **`src/pipeline/video_processor.py` (Fix M1, L2):** Either remove `inference_stride > 1` or propagate box positions via Kalman/velocity prediction on skipped frames (and only feed `ObjectSpeedEstimator` on actual inference frames), and stagger vertically overlapping label boxes in `render_overlay`.
4. **`src/motion/object_speed.py` (Fix M2):** Compute instantaneous velocity from the most recent short sub-window (e.g., last `0.25–0.35 s`) alongside EMA, or trigger rapid decay/stop when consecutive frame-to-frame displacement drops below threshold.
5. **`src/evaluation/metrics.py` (Fix M3, L3):** Rename `avg_detection_fps` → `avg_processing_fps`, add explicit `avg_inference_fps`, and compute per-event crossing timing error + ID-switch count.
6. **`config/settings.yaml` & `src/calibration/calibrator.py` (Fix M4, M5):** Set `belt_axis: null` by default (magnitude-based unless directional projection is desired) and optionally add 4-point homography calibration for steep camera angles.

---

## 9. Demo Video Audit (`outputs/videos/guardex_demo.mp4`)

- **Playability & Stream Properties:** Verified playable via OpenCV (`250` frames, `960×540`, `25.0 FPS`, `mp4v`, frame diff `15.51`).
- **Required Overlays Verified:** Live bounding boxes, persistent track IDs (`#1`..`#25`), confidence scores, virtual yellow counting line (`COUNT LINE | PASSED: 5`), individual object speeds (`m/s` and `m/m`), independent belt ROI overlay (`BELT ROI [LUCAS_KANADE]: 0.47 m/s (28.1 m/min)`), top telemetry bar (`FPS`, `INF`, `CONF`), and bottom-left synthetic disclosure (`CAM-SYNTH | SCENARIO_1_NORMAL | ... (SYNTHETIC)`) are all present and legible.

---

## 10. Final Readiness Assessment

**Verdict: CONDITIONALLY READY (Technically Credible Prototype; Fix H1/H2/M1–M3 and Validate on 1 Real Video Before Final Industrial Claim)**

- **Strengths:** Clean modular architecture, genuine YOLO11n + ByteTrack execution, mathematically sound independent optical-flow belt speed with explicit reliability reporting and zero fabricated metrics, `100%` synthetic count accuracy with verified `0–4 frame` event alignment, strong speed accuracy (`0.0016–0.0139 m/s` belt MAE), `21/21` passing tests, and complete documentation.
- **Why Conditional:** Before claiming production/real-world readiness, resolve the `37.85 ms` optical-flow CPU bottleneck (`H1`), bound Streamlit session-state buffers (`H2`), fix `inference_stride > 1` (`M1`), and execute at least one validation pass on real recorded conveyor footage (clearly separated from synthetic results).
