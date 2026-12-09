# Guardex AI — Real-Time Conveyor Belt Computer Vision Monitor

An end-to-end, modular computer vision system for industrial conveyor belt monitoring that simultaneously measures:

1. **Object Throughput** — Persistent multi-object detection, tracking, and hysteresis-protected line counting.
2. **Individual Object Speed** — Timestamped multi-frame velocity estimation in calibrated physical units (`m/s`, `m/min`) or uncalibrated pixel speed (`px/s`).
3. **Independent Conveyor Belt Speed** — Visual optical-flow estimation over an exposed belt-only ROI with object bounding-box exclusion, outlier rejection, lighting normalization, stop detection, and explicit reliability reporting.

---

## System Architecture

```mermaid
flowchart LR
    SRC["Video Source<br/>(Webcam / Video File / Upload)"] --> PRE["Frame Preprocessor<br/>(Resize & Timestamp)"]
    PRE --> DET["YOLOv11n Detector<br/>(CUDA / CPU Fallback)"]
    DET --> TRK["ByteTrack Tracker<br/>(Persistent IDs)"]
    TRK --> CNT["Virtual Line Counter<br/>(Hysteresis + Unique IDs)"]
    TRK --> OSPD["Individual Object Speed<br/>(dx / dt + EMA Smoothing)"]
    PRE --> BSPD["Independent Belt Speed<br/>(LK / Farneback / Marker Flow)"]
    TRK -- "Exclude Object BBoxes" --> BSPD
    CAL["Spatial Calibrator<br/>(Manual / Reference / Uncalibrated)"] --> OSPD
    CAL --> BSPD
    CNT --> HUD["Annotated Video &<br/>Streamlit Dashboard"]
    OSPD --> HUD
    BSPD --> HUD
```

### Core Engineering Guarantees

- **True Belt-vs-Object Independence:** `BeltSpeedEstimator` masks out every detected and tracked object bounding box (plus configurable margin) inside the belt ROI before computing optical flow. It never copies object speeds as belt speed.
- **No Fabricated Physical Units:** Without valid calibration (`manual` or `reference`), `Calibrator` withholds `m/s` and `m/min` and reports `px/s` only.
- **Explicit Reliability State:** When belt surface texture is uniform (`low_surface_texture`), objects occlude the ROI (`roi_occluded`), or flow residuals exceed MAD thresholds, the system reports `UNRELIABLE` instead of inventing a speed.
- **Real Elapsed Time:** Velocity is computed from actual frame timestamps (`displacement / elapsed_time`), remaining accurate under variable FPS or inference stride.

---

## Key Features

- **Object Detection & Tracking:** Ultralytics `yolo11n.pt` + ByteTrack with configurable confidence threshold, input resolution, inference stride, included/excluded classes, and automatic GPU-to-CPU fallback.
- **Virtual Counting Line:** Configurable arbitrary line segment, center-point tracking, signed-distance hysteresis deadband to prevent oscillation double-counting, unique `counted_ids` set, and forward/reverse/bidirectional support.
- **Individual Object Speed:** Multi-frame rolling timestamp window, EMA smoothing, tracking-gap recovery, jump-outlier rejection, and stopped-object detection.
- **Independent Belt Speed:**
  - **Lucas-Kanade Sparse Optical Flow** (default, with forward-backward consistency check and MAD outlier rejection).
  - **Farneback Dense Optical Flow** (alternative dense grid sampling).
  - **Marker / Phase Correlation Mode** (for low-texture belts with periodic cleats or fiducial markers).
  - Frame-to-frame brightness alignment + CLAHE to handle overhead factory lighting variations.
- **Streamlit Industrial Dashboard (`app.py`):** Live annotated video feed, 6 real-time KPI cards, count/belt-speed/object-speed Plotly charts, active track table, counting event log, and interactive controls for source, device, confidence, resolution, counting line, belt ROI, and calibration.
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
│   └── calibration.yaml            # Spatial calibration config (manual / reference)
├── src/
│   ├── calibration/calibrator.py
│   ├── counting/object_counter.py
│   ├── detection/
│   │   ├── model_loader.py         # CUDA auto-detection + CPU fallback + weights download
│   │   └── detector.py
│   ├── tracking/object_tracker.py  # ByteTrack wrapper + IoU fallback
│   ├── motion/
│   │   ├── object_speed.py
│   │   ├── optical_flow.py
│   │   └── belt_speed.py
│   ├── pipeline/video_processor.py # Unified frame processing & overlay renderer
│   ├── dashboard/components.py
│   ├── evaluation/metrics.py       # Quantitative ground-truth evaluator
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
│   └── reports/                    # Evaluation reports & assignment drafts
└── tests/                          # Pytest unit & integration suite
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

### Measured Benchmark Results (NVIDIA RTX 3050 6GB Laptop GPU + CPU Fallback)

| Scenario | Device | Frames | GT/Pred Passed | Count Acc (%) | Event Δf / Δt | GT/Pred IDs (Sw) | Obj MAE (m/s) | Belt MAE (m/s) | Belt Rel (%) | Proc FPS | Inf FPS | Inf (ms) | Total (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scenario_1_normal` | `cuda:0` | 250 | 5/5 | 100.00% | 1.4f / 0.056s | 7/8 (2) | 0.0137 | 0.0037 | 100.0% | 38.37 | 52.17 | 19.17 | 26.12 |
| `scenario_2_dense_overlap` | `cuda:0` | 200 | 6/6 | 100.00% | 1.5f / 0.060s | 10/10 (0) | 0.0130 | 0.0031 | 100.0% | 45.34 | 61.98 | 16.13 | 22.57 |
| `scenario_3_variable_stop` | `cuda:0` | 275 | 5/5 | 100.00% | 1.8f / 0.072s | 6/10 (4) | 0.0312 | 0.0147 | 100.0% | 45.93 | 60.96 | 16.40 | 22.46 |
| `scenario_1_normal` | `cpu` | 250 | 5/5 | 100.00% | 1.4f / 0.056s | 7/8 (2) | 0.0137 | 0.0037 | 100.0% | 12.41 | 12.86 | 77.77 | 83.81 |

- **Automated Test Suite (`pytest tests -v`):** `26 passed` covering object counting, hysteresis, forward/reverse crossings, rapid stop detection, independent optical flow (Lucas-Kanade, Farneback, Marker, angled conveyors, unreliable reset), manual/reference/4-point homography calibration, pipeline integration, stride-1 enforcement, failure handling, and CPU fallback.
- **Demo Video:** `outputs/videos/guardex_demo.mp4` (`250` frames, `5` passed, `38.22 FPS` processing speed, `19.53 ms` inference latency; synthetic conveyor feed).
- **Sample Screenshots:** `outputs/screenshots/demo_frame_0035.png`, `outputs/screenshots/demo_frame_0095.png`, `outputs/screenshots/demo_frame_0165.png`.

---

## Known Limitations

1. **Belt Surface Texture Requirement:** Optical flow (`lucas_kanade` / `farneback`) requires visible surface texture or markings on a stationary camera feed. Completely uniform, featureless belts report `UNRELIABLE (low_surface_texture)` unless painted/periodic cleats are present for `marker` mode.
2. **Planar Calibration Approximation:** `manual` and `reference` calibration assume a single pixel-to-meter scale factor along the belt plane; steep camera tilt introduces perspective foreshortening across the far vs. near edges of the belt.
3. **Pretrained COCO Classes:** Default `yolo11n.pt` detects standard COCO object categories (`bottle`, `suitcase`, `cup`, `book`, etc.). Domain-specific factory parts (e.g., PCBs, castings) require fine-tuning custom YOLO weights while keeping the rest of the pipeline unchanged.
4. **Severe Full-ROI Occlusion:** If tightly packed items cover >90% of the belt ROI simultaneously, insufficient exposed belt pixels exist to compute independent belt flow, triggering `roi_occluded` / `insufficient_features` until belt surface reappears.

---

## Dependencies

Key libraries (`requirements.txt`): `torch`, `torchvision`, `ultralytics`, `opencv-python`, `numpy`, `scipy`, `lap`, `streamlit`, `pandas`, `plotly`, `pillow`, `pyyaml`, `python-dotenv`, `psutil`, `pytest`.
#   G u a r d e x - A I - - - A s s i g n m e n t  
 