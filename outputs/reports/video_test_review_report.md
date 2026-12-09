# Guardex AI — User Test Video & Dashboard Result Review

**Review Date:** 2026-12-10  
**Input Test Video:** `C:\Users\ACER\Videos\Screen Recordings\Screen Recording 2026-12-09 234815.mp4` (`987` frames, `30.00 FPS`, `1920×1080`, `32.90 s`)  
**Dashboard Result Recording:** `C:\Users\ACER\Videos\Screen Recordings\Screen Recording 2026-12-09 235850.mp4` (`7273` frames, `30.00 FPS`, `1920×1020`, `242.43 s`)

---

## 1. Observed Run Metrics (Verified from Videos & Diagnostic Pass)

Running the exact pipeline configuration (`config/settings.yaml` + `config/calibration.yaml`) over all `987` frames of `Screen Recording 2026-12-09 234815.mp4` produced:

- **Frames Processed:** `987 / 987` (`100%` completed, `End of video file reached.`, zero crashes)
- **Frames with Detections:** `463 / 987` (`46.9%`)
- **Detected COCO Classes:** `laptop` (217), `suitcase` (128), `donut` (118), `toilet` (115), `car` (83), `truck` (46), `chair` (32), `bottle` (23), `tv` (23), `keyboard` (21), `traffic light` (16), `bus` (13), `remote` (8), `cell phone` (7), `cup` (6), `train` (5), `cake` (4), `bed` (2), `sink`/`umbrella`/`bird`/`parking meter`/`oven` (1 each)
- **Unique Track IDs Issued:** `72`
- **Objects Passed (`total_passed`):** `0`
- **Belt Optical Flow:** `909 / 987` frames marked reliable, `225` frames marked stopped, peak spike **`3.39 m/s`**
- **Dashboard Playback Duration:** `242.43 s` (~4 minutes) to process a `32.90 s` video (`14.1–15.2 FPS` inside Streamlit)

---

## 2. What Is Good (Strengths Confirmed in Your Live Test)

1. **System Stability & Crash-Free Execution:** The `StreamlitDuplicateElementId` error is completely resolved. Your `35.4 MB` video uploaded cleanly, ran on `cuda:0`, updated all 6 KPI cards, live video feed, active track table, and 3 Plotly charts across all 987 frames, and exited cleanly at EOF.
2. **Genuine Independent Belt Motion:** During stationary single-conveyor shots (e.g., `t=97s` and `t=145s` in your recording), Lucas-Kanade optical flow measured steady belt motion (`0.45 m/s` and `0.76 m/s`) independently of object detections (`VISIBLE: 0`). When a close-up carton filled the ROI (`t=194s`), it accurately detected `BELT ROI: STOPPED (0.00 m/s)`.
3. **Transparent Calibration & Telemetry:** The dashboard accurately surfaced its active calibration (`278.29 px/m`), GPU inference latency (`37.1–58.9 ms`), and end-to-end FPS (`14.1–15.2 FPS`).

---

## 3. What Is Bad (Root Causes of `Objects Passed = 0`, Misclassifications, & Slow Playback)

1. **Test Video Is a Multi-Cut Commercial Montage, Not a Stationary CCTV Feed (CRITICAL):**
   - `234815.mp4` is a screen recording of a YouTube *Intralox* promo video containing **frequent camera cuts, zooming/panning close-ups, burned-in subtitles** (`"The omnidirectional belts..."`, `"Products rest on free-spinning rollers..."`), a YouTube player progress bar, and a browser extension icon (`Toggle Apollo`).
   - Camera cuts create instantaneous full-frame pixel jumps, causing the **`3.39 m/s` belt speed spike** visible in your Plotly chart.
   - Extreme close-ups and moving handheld shots violate the stationary-camera prerequisite of optical-flow belt measurement.

2. **COCO-80 Model Cannot Detect Plain Cardboard Cartons (CRITICAL FOR REAL PACKAGES):**
   - Pretrained `yolo11n.pt` (COCO-80) has **no class for `cardboard box`, `carton`, or `parcel`**. As seen at `t=97s` and `t=242s` in your screen recording, clear brown boxes right in the middle of the belt produced **`VISIBLE: 0`**, while rollers, side rails, and textured belts were misclassified as `toilet`, `donut`, `laptop`, `car`, and `truck` (`72` noisy track IDs).

3. **Counting Line Orientation Mismatch (`Objects Passed = 0`):**
   - In the scenes where items did move cleanly, they traveled **vertically** (top-to-bottom or bottom-to-top). The default counting line in `config/settings.yaml` is a **vertical** center line (`[0.532, 0.229, 0.529, 0.790]`) built for **horizontal** (left-to-right) belts—so vertically moving items never crossed it.

4. **Slow Dashboard Playback (`242 s` for a `33 s` Video):**
   - Calling `frame_placeholder.image(rgb)` in Streamlit PNG-encodes a `960×540` frame on every single frame, throttling UI throughput to `~14 FPS` (making a `33 s` video take 4+ minutes to finish).

5. **Minor UI & Config Polish Issues Visible in Your Recording:**
   - Metric label `"Independent Belt Speed"` truncates to `"Independent Belt Sp..."`, and the `Active Tracked Objects` table `State` column slightly clips (`TRAC`, `STOP`).
   - Applying the synthetic `278.29 px/m` calibration to an arbitrary web clip yields uncalibrated `m/s` values (arbitrary scale).
   - You have no one-click counting line orientation presets (`Horizontal` / `Vertical`) in the sidebar.

---

## 4. Recommended Next Steps to Make the Project 100% Submission-Ready

1. **Add Open-Vocabulary Parcel/Box Detection Support (YOLO-World / Custom Class Mode):**
   - Keep fast `yolo11n.pt` as the lightweight default, **and** add optional Ultralytics `yolov8s-worldv2.pt` support (e.g., `classes: ["cardboard box", "parcel", "package", "bottle", "can", "crate"]`) so real industrial boxes and cartons are detected accurately without hallucinating `toilet`/`car`/`laptop`.
2. **Add Scene-Cut Guard in `BeltSpeedEstimator`:**
   - Reject instantaneous full-frame jump spikes (`> max_plausible_frame_shift_px` or sudden global frame MAD jump) as `UNRELIABLE (scene_cut_or_camera_shake)` instead of plotting a `3.39 m/s` spike.
3. **Speed Up Streamlit Live Display (~3× Faster):**
   - Encode the Streamlit preview image as JPEG (`cv2.imencode(".jpg", ..., [IMWRITE_JPEG_QUALITY, 80])`) or throttle preview frames to ~15–20 Hz while processing frames at full GPU speed so a `30 s` video finishes in `~15–25 s` instead of `242 s`.
4. **Fix Sidebar Usability & UI Clipping:**
   - Add one-click Counting Line presets (`Horizontal Belt (Vertical Line)` / `Vertical Belt (Horizontal Line)`) and shorten KPI title `"Belt Speed"` so nothing truncates.
5. **Use a Proper Real-World Validation Video:**
   - Replace the edited YouTube montage with either:
     - **(A)** A clean **single-camera, stationary, unedited** overhead/angled conveyor clip (no cuts, no subtitles, no camera pans), **or**
     - **(B)** A short 15–20 s stationary phone/webcam recording of real objects (bottles, cups, boxes) moving on a surface/belt with a known reference ruler, calibrated via `reference` mode (`2` points + known meters).
6. **Final Verification & Clean Repo Packaging:**
   - Re-run `pytest`, GPU/CPU benchmarks, update `outputs/reports/evaluation_report.md` and `README.md`, and record a clean final submission demo video (clearly labeling synthetic vs. real footage).
