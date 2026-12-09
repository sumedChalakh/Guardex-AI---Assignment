# Engineering Explanation Draft — Conveyor Belt CV System

> **Draft Notice:** This document is a plain-language draft explaining the problem and engineering reasoning, prepared for you to review and rewrite in your own words.

## What Problem Are We Solving?

In a factory or warehouse, monitoring a conveyor belt manually doesn't scale well, and basic object detection alone isn't enough. A practical monitoring system needs to answer three separate questions at the same time:

1. **How many items passed a checkpoint?**
2. **How fast is each individual item moving?**
3. **How fast is the conveyor belt itself moving—even if no items are on it, or if items are sliding or jammed?**

That third requirement is the key engineering challenge. A shortcut would be to average the speed of detected boxes and call that the "belt speed." However, if items are sliding, rolling, being pushed, or temporarily jammed while the belt keeps running underneath, object speed and belt speed are not the same thing. Worse, if the belt is empty, averaging object speeds gives zero even when the belt is running at full speed.

## How the System Works Step by Step

### 1. Detecting and Tracking Items
Each incoming video frame is passed through a lightweight YOLO11n object detector. YOLO11n was chosen because it runs fast enough for real-time video on a laptop GPU (RTX 3050 6 GB) and falls back cleanly to CPU when no GPU is available. We configure it to ignore classes like `person` so nearby operators aren't mistaken for conveyor cargo.

Raw detections only tell us where objects are in a single frame. To follow the *same* item across frames, we pass the detections into ByteTrack. ByteTrack assigns each item a persistent ID and uses motion prediction plus two-stage confidence matching to keep that ID stable even when items pass close together or briefly drop out for a frame or two.

### 2. Counting Items Without Double-Counts
To count throughput, we place a virtual counting line across the belt. Instead of checking whether a bounding box overlaps the line (which would count the same wide box on 10 consecutive frames), we track the **center point** of each object and record which side of the line it starts on.

To prevent an object that wobbles or jitters right on the boundary from triggering multiple counts, we use a **hysteresis deadband** around the line—the center point must move clearly past the margin on the opposite side before a crossing registers. We also keep a set of already-counted track IDs so each item is counted only once, even if it reverses direction, while supporting configurable forward, reverse, or bidirectional counting.

### 3. Measuring Individual Object Speed
For each tracked ID, we store a short rolling window of `(timestamp, x, y)` center positions. Speed is calculated as straight-line pixel displacement divided by **actual elapsed time** (`dt = t_end - t_start`), rather than assuming a fixed frame rate—this stays accurate even if the camera or detector drops frames. We smooth the raw values with an exponential moving average (EMA) to reduce bounding-box jitter, reset the window if an ID disappears for too long, and mark items below a small threshold as stopped.

To convert `pixels/second` into `meters/second` and `meters/minute`, the system uses a calibration module (`Calibrator`). Users can either enter `pixels_per_meter` directly or click/enter two reference points on the image with a known physical distance in meters. If no valid calibration is active, the system explicitly reports pixel speeds (`px/s`) rather than pretending pixels are meters.

### 4. Measuring Belt Speed Independently
To measure the conveyor belt independently of the cargo on top of it, we define a belt-only Region of Interest (ROI) and **mask out every detected and tracked object bounding box** (plus a small safety padding). Only the exposed rubber belt pixels remain visible to the motion estimator.

Inside that masked belt area, we run **Lucas-Kanade sparse optical flow** (with **Farneback dense optical flow** and a **marker phase-correlation** mode available as alternatives):
- First, we align frame-to-frame brightness and apply gentle local contrast normalization (CLAHE) so flickering factory lights don't look like belt motion.
- Next, we find texture corners on the exposed belt, track them to the next frame, and perform a forward-backward consistency check to discard bad matches.
- Then we apply Median Absolute Deviation (MAD) outlier rejection to find the dominant belt velocity vector, divide by actual elapsed time, smooth it, and check whether the belt has stopped.

Crucially, if the belt surface is completely smooth with no visible texture, or if objects cover almost the entire ROI, the system detects low texture variance or insufficient inlier points and reports **`UNRELIABLE`** instead of guessing a fake speed.

### 5. Testing Without a Physical Factory Camera
Because we don't have a live factory conveyor camera connected during development, we built a deterministic synthetic CCTV simulator (`scripts/generate_synthetic_data.py`). It renders a textured belt with objects in metric world coordinates, projects the scene through a tilted CCTV perspective transform, adds lighting changes and sensor noise, and saves exact frame-by-frame ground truth. We clearly label all synthetic footage as synthetic and use it for automated regression testing and benchmarking rather than claiming it proves real-world factory performance.
