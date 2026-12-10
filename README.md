# Guardex AI — Real-Time Conveyor Belt Computer Vision Monitor

An end-to-end, modular, edge-ready computer vision system for industrial conveyor belt monitoring that simultaneously measures:

1. **Object Throughput** — Persistent multi-object detection, ByteTrack tracking, and hysteresis-protected virtual line counting.
2. **Individual Object Speed** — Timestamped multi-frame velocity estimation in calibrated physical units (`m/s`, `m/min`) or uncalibrated pixel speed (`px/s`).
3. **Independent Conveyor Belt Speed** — Visual optical-flow estimation over an exposed belt-only ROI/polygon with object bounding-box exclusion, outlier rejection, lighting normalization, scene-cut guards, stop detection, and explicit reliability reporting.

---

## System Architecture

```mermaid
flowchart LR
    SRC["Video Source<br/>(Webcam / Video File / Upload)"] --> PRE["Frame Preprocessor<br/>(Resize & Timestamp)"]
    PRE --> DET["YOLOv11n Edge Detector<br/>(CUDA / CPU + Class-Agnostic Dedup)"]
    DET --> ROIF["Belt-ROI Filter &<br/>Optional MOG2 Parcel Fallback"]
    ROIF --> TRK["ByteTrack Tracker<br/>(Persistent IDs)"]
    TRK --> CNT["Virtual Line Counter<br/>(Hysteresis + Unique IDs)"]
    TRK --> OSPD["Individual Object Speed<br/>(dx / dt + Rapid Stop Detection)"]
    PRE --> BSPD["Independent Belt Speed<br/>(0.5x LK / Farneback / Marker Flow)"]
    TRK -- "Exclude Object BBoxes" --> BSPD
    CAL["Spatial Calibrator<br/>(Manual / Reference / 4-Pt Homography)"] --> OSPD
    CAL --> BSPD
    CNT --> HUD["Annotated Video &<br/>Streamlit Dashboard"]
    OSPD --> HUD
    BSPD --> HUD
```

### Core Engineering Guarantees

- **True Belt-vs-Object Independence:** `BeltSpeedEstimator` masks out every detected and tracked object bounding box (plus configurable margin) inside the belt ROI/polygon before computing optical flow. It never copies object speeds as belt speed.
- **No Fabricated Physical Units:** Without valid calibration (`manual`, `reference`, or `homography`), `Calibrator` withholds `m/s` and `m/min` and reports `px/s` only.
- **Explicit Reliability State:** When belt surface texture is uniform (`low_surface_texture`), objects occlude the ROI (`roi_occluded`), scene cuts/camera jumps occur (`scene_cut_or_camera_jump`), or flow residuals exceed MAD thresholds, the system reports `UNRELIABLE` instead of inventing a speed.
- **Real Elapsed Time & Inference Safety:** Velocity is computed from actual frame timestamps (`displacement / elapsed_time`), and `inference_stride` is enforced at `1` so stale bounding boxes never corrupt speed or belt exclusion masks.

---

## Key Features

- **Edge-Optimized Object Detection & Tracking:** Ultralytics `yolo11n.pt` (5.4 MB) + ByteTrack (`track_buffer=45`, `min_track_hits=3`) with class-agnostic overlap/containment deduplication, optional Belt-ROI detection filtering (ignoring off-belt clutter), optional lightweight CPU `MOG2` parcel fallback for unlabeled cartons, configurable classes/resolutions (`320 / 416 / 480 / 640`), custom `.pt/.onnx` weight path support, and automatic GPU-to-CPU fallback.
- **Virtual Counting Line:** Configurable arbitrary line segment with one-click presets (`Horizontal Belt`, `Vertical Belt`, `Custom`), center-point tracking, signed-distance hysteresis deadband, unique `counted_ids` set, and `both` / `negative` / `positive` direction support.
- **Individual Object Speed:** Multi-frame rolling window + shorter recent sub-window (`0.28 s`), EMA smoothing, `4`-frame rapid stop detection, tracking-gap recovery, and jump-outlier rejection.
- **Independent Belt Speed:**
  - **Lucas-Kanade Sparse Optical Flow** (default, 0.5x downscaled ROI with cached CLAHE, forward-backward consistency check, and MAD outlier rejection).
  - **Farneback Dense Optical Flow** and **Marker / Phase Correlation Mode**.
  - **4-Point Polygon ROI Support** (`roi_polygon_normalized`) to exclude stationary conveyor side rails and background floors on angled CCTV views.
  - Omnidirectional 2D belt speed magnitude (`belt_axis: null`) or explicit directional projection.
- **Streamlit Industrial Dashboard (`app.py`):** Live Frame-0 ROI & counting-line setup preview before clicking Start, JPEG-streamed live video feed, 6 real-time KPI cards, count/belt-speed/object-speed Plotly charts, active track table, counting event log, bounded session buffers, and `@st.cache_resource` model caching.
- **Synthetic CCTV Simulator & Evaluation Suite:** Perspective-warped factory conveyor simulations with exact world-to-pixel ground truth across normal, dense/overlapping, and variable-speed/stop scenarios.

---

## Project Structure

```text
Guardex AI - Assignment/
├── app.py                          # Streamlit monitoring dashboard
├── main.py                         # CLI runner & demo video recorder
├── requirements.txt                # Python dependencies
├── setup.bat / run.bat / test.bat / generate_demo.bat
├── config/
│   ├── settings.yaml               # Detection, tracking, counting, optical flow config
│   └── calibration.yaml            # Spatial calibration config
├── src/
│   ├── calibration/calibrator.py   # Manual, reference, and 4-point homography calibration
│   ├── counting/object_counter.py  # Decoupled virtual line counter
│   ├── detection/
│   │   ├── model_loader.py         # CUDA auto-detection + CPU fallback + weights download
│   │   ├── detector.py             # Configurable YOLO detector + class-agnostic dedup
│   │   └── parcel_fallback.py      # Optional CPU MOG2 parcel fallback inside belt ROI
│   ├── tracking/object_tracker.py  # ByteTrack wrapper + IoU fallback
│   ├── motion/
│   │   ├── object_speed.py
│   │   ├── optical_flow.py
│   │   └── belt_speed.py
│   ├── pipeline/video_processor.py # Unified frame processing & overlay renderer
│   ├── dashboard/components.py
│   ├── evaluation/metrics.py       # Ground-truth evaluator (count, timing, ID switches, MAE, FPS)
│   └── utils/
│       ├── logger.py
│       └── video_utils.py
├── scripts/
│   ├── download_model.py
│   ├── generate_synthetic_data.py
│   ├── benchmark.py
│   └── run_tests.py
├── data/
│   ├── synthetic/                  # Generated synthetic test MP4 scenarios
│   ├── ground_truth/               # Per-frame JSON ground truth
│   └── samples/
├── models/                         # Downloaded YOLO11n weights
├── outputs/
│   ├── videos/                     # Recorded demo MP4
│   ├── screenshots/                # Sample annotated frames
│   └── reports/                    # Evaluation, audit, and assignment reports
└── tests/                          # Pytest unit & integration suite (30 tests)
```

---

## Installation (Windows)

### Automated Setup
```bat
setup.bat
```
`setup.bat` creates an isolated `.venv`, installs PyTorch (CUDA 12.4 when an NVIDIA GPU is detected, otherwise CPU), installs `requirements.txt`, downloads official `yolo11n.pt` into `models/`, generates synthetic test scenarios, and runs the pytest suite.

### Manual Setup
```bat
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python scripts\download_model.py
python scripts\generate_synthetic_data.py
```

---

## Usage Examples

### Launch Streamlit Monitoring Dashboard
```bat
run.bat
```
Or directly:
```bat
.venv\Scripts\streamlit.exe run app.py
```

### Run Headless CLI & Record Annotated Video
```bat
.venv\Scripts\python.exe main.py --source data\synthetic\scenario_1_normal.mp4 --output outputs\videos\guardex_demo.mp4 --screenshots outputs\screenshots
```

### Run Live Webcam Monitoring
```bat
.venv\Scripts\python.exe main.py --source 0 --show
```

### Run Automated Tests & Benchmarks
```bat
test.bat
.venv\Scripts\python.exe scripts\benchmark.py
```

---

## Evaluation Methodology & Measured Benchmarks

Evaluation is performed by `scripts/benchmark.py` and `src/evaluation/metrics.py` against deterministic synthetic ground truth in `data/ground_truth/`.

> **Disclaimer:** Synthetic scenarios (`data/synthetic/`) are used for development, calibration verification, and regression testing. They are **not** proof of real-world factory camera accuracy.

### Synthetic Scenario Benchmark Results (`NVIDIA RTX 3050 6GB Laptop GPU` + CPU Fallback)

| Scenario | Device | Frames | GT/Pred Passed | Count Acc (%) | Event Δf / Δt | GT/Pred IDs (Sw) | Obj MAE (m/s) | Belt MAE (m/s) | Belt Rel (%) | Proc FPS | Inf FPS | Inf (ms) | Total (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scenario_1_normal` | `cuda:0` | 250 | 5/5 | 100.00% | 1.4f / 0.056s | 7/7 (0) | 0.0046 | 0.0037 | 100.0% | 13.14* | 17.42* | 57.42 | 74.92 |
| `scenario_2_dense_overlap` | `cuda:0` | 200 | 6/6 | 100.00% | 1.5f / 0.060s | 10/10 (0) | 0.0047 | 0.0031 | 100.0% | 13.33* | 17.42* | 57.41 | 75.64 |
| `scenario_3_variable_stop` | `cuda:0` | 275 | 5/5 | 100.00% | 1.8f / 0.072s | 6/6 (0) | 0.0240 | 0.0147 | 100.0% | 13.31* | 16.92* | 59.11 | 77.04 |
| `scenario_1_normal` (prior unthrottled GPU run) | `cuda:0` | 250 | 5/5 | 100.00% | 1.4f / 0.056s | 7/8 (2) | 0.0137 | 0.0037 | 100.0% | 38.37 | 52.17 | 19.17 | 26.12 |
| `scenario_1_normal` | `cpu` | 250 | 5/5 | 100.00% | 1.4f / 0.056s | 7/8 (2) | 0.0137 | 0.0037 | 100.0% | 12.41 | 12.86 | 77.77 | 83.81 |

*\*Laptop GPU throughput varies with Windows AC/battery power-limit state (`13.1–13.3` Proc FPS throttled vs `38.4–45.9` Proc FPS unthrottled).*

### Real-World Warehouse Video Check (Qualitative Observation)
Tested on a stationary 20.25 s (`607`-frame, `1080p`, `29.97 FPS`) real warehouse parcel conveyor clip using the `Angled Side-View Conveyor` 4-point belt polygon, `filter_to_belt_roi=true`, and `negative` crossing direction:
- Belt-ROI filtering eliminated off-belt warehouse clutter (`teddy bear`, `bird`, `couch`, `chair` dropped to `0`), and polygon masking prevented stationary side-rail edges from pulling belt optical flow toward zero (`0.257 m/s` median belt speed vs `0.291 m/s` median parcel speed under baseline `278.29 px/m` scale).
- *Note:* Because the clip had no on-site physical ruler measurement, physical `m/s` figures on that clip are relative/uncalibrated rather than site-verified ground truth.

### Automated Tests & Artifacts
- **Pytest Suite (`pytest tests -v`):** **`30 passed in 12.15s`** covering object counting, hysteresis, forward/reverse crossings, rapid stop detection, independent optical flow (Lucas-Kanade, Farneback, Marker, angled conveyors, scene-cut guard, polygon ROI isolation, unreliable reset), manual/reference/4-point homography calibration, pipeline integration, stride-1 enforcement, class-agnostic deduplication, belt-ROI filtering, MOG2 parcel fallback, failure handling, and CPU fallback.
- **Demo Video:** `outputs/videos/guardex_demo.mp4` (synthetic conveyor feed).
- **Sample Screenshots:**

![Demo Frame 0095](outputs/screenshots/demo_frame_0095.png)
![Demo Frame 0165](outputs/screenshots/demo_frame_0165.png)

---

## Known Limitations

1. **Belt Surface Texture Requirement:** Optical flow (`lucas_kanade` / `farneback`) requires visible surface texture or markings on a stationary camera feed. Smooth featureless belts report `UNRELIABLE (low_surface_texture)` unless periodic cleats/markings allow `marker` mode.
2. **Scalar vs. Planar Perspective Speed:** `Calibrator` supports 4-point planar homography (`CalibrationMode.HOMOGRAPHY`), while `ObjectSpeedEstimator` and `BeltSpeedEstimator` currently apply scalar `px_per_sec_to_mps` calibration unless extended to per-point metric projection under steep camera tilt.
3. **Pretrained COCO-80 Classes:** Default `yolo11n.pt` recognizes COCO classes (`bottle`, `suitcase`, `cup`, `book`, etc.) rather than dedicated `cardboard box` / `parcel` classes. Unlabeled brown boxes may be classified as `book`/`suitcase` or require the optional `Generic Parcel Fallback (MOG2)` / fine-tuned YOLO weights.
4. **Severe Full-ROI Occlusion:** If tightly packed items cover almost the entire belt ROI simultaneously, insufficient exposed belt pixels remain for optical flow, triggering `roi_occluded` / `insufficient_features` until belt surface reappears.

---

## Dependencies

Key libraries (`requirements.txt`): `torch`, `torchvision`, `ultralytics`, `opencv-python`, `numpy`, `scipy`, `lap`, `streamlit`, `pandas`, `plotly`, `pillow`, `pyyaml`, `python-dotenv`, `psutil`, `pytest`.
