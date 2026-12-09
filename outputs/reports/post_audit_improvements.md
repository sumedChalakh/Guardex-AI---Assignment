# Guardex AI — Post-Audit Engineering Improvements Report

**Date:** 2026-12-09  
**Baseline Reference:** [independent_audit.md](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/outputs/reports/independent_audit.md) (preserved unchanged)

---

## 1. Issues Addressed & Files Modified

| Priority / Audit ID | Summary of Fix | Files Modified |
|---|---|---|
| **Priority 1 (H1, L1)** | Downscale belt ROI & binary exclusion mask to `0.5x` (`INTER_AREA` / `INTER_NEAREST`) when `min(w, h) >= 64`; scale displacement vectors back `1 / applied_scale`; cache `cv2.CLAHE` instance and normalized previous ROI (`_prev_scaled_norm`); measure raw texture variance via 2×2 stride so downscale smoothing never alters texture thresholds; reset `_smoothed_px_per_sec` after `>= 0.5 s` of consecutive unreliable frames; preserve forward-backward consistency check and MAD filtering. | [optical_flow.py](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/src/motion/optical_flow.py), [belt_speed.py](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/src/motion/belt_speed.py) |
| **Priority 2 (H2, L4)** | Cache immutable `(model, device_info)` via `@st.cache_resource` (`get_cached_yolo_model`) while creating fresh per-session `ObjectDetector` + `VideoProcessor` instances (no shared mutable tracker/counter/speed state); bound `history_rows` (`400`), `object_speed_rows` (`800`), and `counting_events` (`100`); throttle table (`0.15 s`) and chart (`0.35 s`) refreshes; sanitize uploaded filename via `Path(uploaded.name).name` and skip redundant disk writes on reruns. | [app.py](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/app.py) |
| **Priority 3 (M1, L2)** | Disable `inference_stride > 1` (Option B): enforce `inference_stride = 1` with explicit warning log so stale bounding boxes are never fed into `ObjectSpeedEstimator` or `BeltSpeedEstimator` exclusion masks; removed stride `>1` slider from Streamlit UI; added vertical label staggering in `render_overlay` to reduce adjacent label overlap. | [video_processor.py](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/src/pipeline/video_processor.py), [app.py](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/app.py), [settings.yaml](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/config/settings.yaml) |
| **Priority 4 (M2)** | Added `recent_window_seconds=0.28` sub-window blending (prioritized during >25% acceleration/deceleration divergence) and consecutive low-displacement frame tracking (`stop_consecutive_frames=4`, `stop_step_px_threshold=1.6`) verified over the stop-tail span, while preserving `max_gap_seconds` resets so tracking gaps never fabricate zeros. | [object_speed.py](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/src/motion/object_speed.py), [settings.yaml](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/config/settings.yaml) |
| **Priority 5 (M3, L3)** | Renamed `avg_detection_fps` → `avg_processing_fps`; added separate `avg_inference_fps`; added 1-to-1 greedy crossing event matching (`matched_crossing_events`, `mean_crossing_frame_error`, `mean_crossing_time_error_sec`) and GT-to-track `id_switches` statistics; updated `evaluation_report.md` and `.json` schemas. | [metrics.py](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/src/evaluation/metrics.py), [benchmark.py](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/scripts/benchmark.py) |
| **Priority 6 (M4)** | Changed default `belt_axis` to `null` in `settings.yaml` and `BeltSpeedEstimator` so full 2D belt motion magnitude is measured regardless of conveyor angle, while preserving directional projection when an axis vector is explicitly configured. | [settings.yaml](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/config/settings.yaml), [belt_speed.py](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/src/motion/belt_speed.py) |
| **Priority 7 (M5)** | Added validated 4-point planar perspective calibration (`CalibrationMode.HOMOGRAPHY`, `Calibrator.from_homography`, `image_to_world_meters`, `pixel_points_to_meters`) alongside existing `manual`, `reference`, and `uncalibrated` modes. | [calibrator.py](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/src/calibration/calibrator.py) |
| **Regression Tests & Docs** | Added 5 new unit/regression tests covering angled conveyors, unreliable-streak reset, rapid stop detection, 4-point homography calibration, and `inference_stride > 1` enforcement; updated `README.md` with measured metrics. | [test_belt_speed.py](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/tests/test_belt_speed.py), [test_object_speed.py](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/tests/test_object_speed.py), [test_calibration.py](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/tests/test_calibration.py), [test_pipeline.py](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/tests/test_pipeline.py), [README.md](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/README.md) |

---

## 2. Before / After Performance Comparison

### Optical Flow & Per-Stage Latency (`scenario_3_variable_stop`, `cuda:0`)

| Stage | Before (Audit Baseline) | After (Post-Audit) | Improvement |
|---|---:|---:|---|
| `belt_speed` (Lucas-Kanade) | `37.85 ms` (`p95=49.87 ms`) | **`4.94 ms`** (`p95=7.56 ms`) | **7.66× faster** |
| `overlay` (`render_overlay`) | `7.10 ms` (`p95=10.32 ms`) | **`2.34 ms`** (`p95=3.86 ms`) | **3.03× faster** |
| Object Stop Detection Lag (`t=4.50s` stop) | `~0.62 s` (`0.0 m/s` at `t=5.12s`) | **`~0.14 s`** (`0.0 m/s` at `t=4.64s`) | **~4.4× faster stop response** |

### End-to-End Benchmark Comparison

| Scenario & Device | Before Proc FPS (Unthrottled / Audit) | After Proc FPS | After Inf FPS | After Inf / Total (ms) |
|---|---:|---:|---:|---:|
| `scenario_1_normal` (`cuda:0`) | `31.92` / `10.39` | **`38.37`** | `52.17` | `19.17 / 26.12` |
| `scenario_2_dense_overlap` (`cuda:0`) | `32.36` / `11.34` | **`45.34`** | `61.98` | `16.13 / 22.57` |
| `scenario_3_variable_stop` (`cuda:0`) | `32.09` / `11.44` | **`45.93`** | `60.96` | `16.40 / 22.46` |
| `scenario_1_normal` (`cpu`) | `10.84` / `6.22` | **`12.41`** | `12.86` | `77.77 / 83.81` |

---

## 3. Before / After Accuracy Comparison

| Scenario | Before Obj MAE | After Obj MAE | Before Belt MAE | After Belt MAE | Count Acc | Event Δf / Δt | GT/Pred IDs (Switches) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scenario_1_normal` | `0.0173 m/s` | **`0.0137 m/s`** (-20.8%) | `0.0025 m/s` | `0.0037 m/s` | `100.00%` (`5/5`) | `1.4f / 0.056s` | `7 / 8 (2)` |
| `scenario_2_dense_overlap` | `0.0156 m/s` | **`0.0130 m/s`** (-16.7%) | `0.0016 m/s` | `0.0031 m/s` | `100.00%` (`6/6`) | `1.5f / 0.060s` | `10 / 10 (0)` |
| `scenario_3_variable_stop` | `0.0601 m/s` | **`0.0312 m/s`** (-48.1%) | `0.0139 m/s` | `0.0147 m/s` | `100.00%` (`5/5`) | `1.8f / 0.072s` | `6 / 10 (4)` |

- Belt reliability remained **`100.0%`** across all three scenarios.

---

## 4. Tests & Verifications Executed

1. **Pytest Suite (`.venv\Scripts\python.exe -m pytest tests -v`):** **`26 passed in 4.55s`** (including 5 new regression/feature tests).
2. **Streamlit `AppTest` + Consecutive Sessions:** Passed initial render, `Start`/`Stop` button cycle, and 3 consecutive dashboard session runs (`632.0 MB → 673.7 MB`, `+41.7 MB`, 0 exceptions).
3. **GPU & CPU Benchmarks (`scripts/benchmark.py` & `evaluate_scenario(..., device_override="cpu")`):** All scenarios completed and updated [evaluation_report.md](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/outputs/reports/evaluation_report.md) and `evaluation_report.json`.
4. **Demo Video Verification ([guardex_demo.mp4](file:///e:/SUMED_DATA/Guardex%20AI%20-%20Assignment/outputs/videos/guardex_demo.mp4)):** Re-recorded (`250` frames, `5` passed, `38.22 FPS` processing speed, `19.53 ms` avg inference latency); verified playable (`960×540`, `25.0 FPS`, frame diff `15.42`, synthetic watermark intact).

---

## 5. Remaining Limitations

1. **No Real-World Camera Footage Tested:** All verified accuracy metrics remain from synthetic CCTV scenarios (`data/synthetic/`). Real factory camera footage or webcam validation is still required before claiming production accuracy.
2. **COCO Pretrained Classes:** Default `yolo11n.pt` recognizes COCO-80 classes; custom factory items require domain-specific YOLO fine-tuning.
3. **Scalar vs. Homography Speed Integration:** `Calibrator` now supports 4-point planar homography (`pixel_points_to_meters`), while `ObjectSpeedEstimator` and `BeltSpeedEstimator` still default to scalar `px_per_sec_to_mps` unless updated to pass endpoint pairs for steep off-angle views.
4. **Optical Flow Surface Texture Requirement:** Smooth, featureless conveyor belts without cleats/markers still trigger `UNRELIABLE (low_surface_texture)`.
