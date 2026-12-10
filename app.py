"""Guardex AI - Industrial Conveyor Belt Monitoring Dashboard (Streamlit)."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration.calibrator import Calibrator
from src.dashboard.components import (
    build_count_chart,
    build_object_history_chart,
    build_speed_chart,
    inject_industrial_css,
    render_top_metrics,
)
from src.detection.detector import ObjectDetector
from src.detection.model_loader import load_yolo_model
from src.pipeline.video_processor import VideoProcessor
from src.utils.logger import load_yaml_config
from src.utils.video_utils import VideoSource

MAX_HISTORY_ROWS = 400
MAX_OBJECT_SPEED_ROWS = 800
MAX_COUNTING_EVENTS = 100
PREVIEW_REFRESH_INTERVAL_SEC = 0.065
KPI_REFRESH_INTERVAL_SEC = 0.20
TABLE_REFRESH_INTERVAL_SEC = 0.25
CHART_REFRESH_INTERVAL_SEC = 0.50

st.set_page_config(
    page_title="Guardex AI | Conveyor Belt CV Monitor",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_industrial_css()


@st.cache_resource(show_spinner="Loading YOLO model...")
def get_cached_yolo_model(model_path: str, model_name: str, device: str) -> Tuple[Any, Any]:
    """Cache only immutable model weights and device metadata across Start/Stop interactions.

    Mutable tracking, counting, and speed estimators are created fresh per VideoProcessor session
    so independent runs never share mutable state.
    """
    return load_yolo_model(model_path=model_path, model_name=model_name, requested_device=device)


@st.cache_data(show_spinner=False, max_entries=8)
def load_preview_frame_bgr(video_path: str, target_w: int, target_h: int) -> Any:
    """Read and resize Frame 0 once for live ROI / counting-line alignment preview."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None
    if frame.shape[1] != target_w or frame.shape[0] != target_h:
        frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return frame


def render_setup_preview_jpg(
    frame_bgr: Any,
    line_norm: List[float],
    roi_norm: List[float],
    poly_norm: Any,
    direction: str,
) -> Any:
    """Draw counting line and belt ROI onto Frame 0 so users can align geometry before Start."""
    import numpy as np

    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    if poly_norm and len(poly_norm) >= 3:
        pts = np.array([[int(round(p[0] * w)), int(round(p[1] * h))] for p in poly_norm], dtype=np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [pts], (0, 200, 140))
        cv2.addWeighted(overlay, 0.12, canvas, 0.88, 0, canvas)
        cv2.polylines(canvas, [pts], isClosed=True, color=(0, 220, 150), thickness=2)
        lbl_pt = (int(pts[0][0]) + 6, max(24, int(pts[0][1]) - 8))
    else:
        rx = int(round(roi_norm[0] * w))
        ry = int(round(roi_norm[1] * h))
        rw = int(round(roi_norm[2] * w))
        rh = int(round(roi_norm[3] * h))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), (0, 200, 140), -1)
        cv2.addWeighted(overlay, 0.12, canvas, 0.88, 0, canvas)
        cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (0, 220, 150), 2)
        lbl_pt = (rx + 6, max(24, ry - 8))

    cv2.putText(canvas, "BELT ROI (ALIGN ON MOVING BELT ONLY)", lbl_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 160), 2, cv2.LINE_AA)

    p1 = (int(round(line_norm[0] * w)), int(round(line_norm[1] * h)))
    p2 = (int(round(line_norm[2] * w)), int(round(line_norm[3] * h)))
    cv2.line(canvas, p1, p2, (0, 235, 255), 3, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"COUNT LINE ({direction.upper()})",
        (max(8, (p1[0] + p2[0]) // 2 - 80), max(28, min(p1[1], p2[1]) - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 235, 255),
        2,
        cv2.LINE_AA,
    )

    ok_jpg, jpg_buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return jpg_buf.tobytes() if ok_jpg else None


def _init_session_state() -> None:
    defaults = {
        "running": False,
        "history_rows": [],
        "object_speed_rows": [],
        "counting_events": [],
        "last_snapshot": {},
        "last_frame_jpg": None,
        "status_message": "Idle. Select source and press Start Processing.",
        "uploaded_tmp_path": None,
        "uploaded_file_sig": None,
        "_chart_seq": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_state()

settings = load_yaml_config(PROJECT_ROOT / "config" / "settings.yaml")
cal_cfg = load_yaml_config(PROJECT_ROOT / "config" / "calibration.yaml").get("calibration", {})

st.title("Guardex AI — Real-Time Conveyor Belt Monitoring System")
st.caption("YOLOv11n Detection • ByteTrack ID Tracking • Independent Optical-Flow Belt Speed")

# ---------------- Sidebar Controls ----------------
with st.sidebar:
    st.header("System Controls")

    source_mode = st.radio(
        "Video Input Source",
        options=["Synthetic Sample Video", "Upload Video", "Local File Path", "Webcam"],
        index=0,
    )

    synthetic_dir = PROJECT_ROOT / "data" / "synthetic"
    synth_files = sorted(synthetic_dir.glob("*.mp4")) if synthetic_dir.exists() else []
    selected_source: Any = None

    if source_mode == "Synthetic Sample Video":
        if synth_files:
            names = [f.name for f in synth_files]
            chosen = st.selectbox("Select Scenario", names, index=0)
            selected_source = str(synthetic_dir / chosen)
            st.info("Synthetic CCTV footage for testing & verification (not live camera footage).")
        else:
            st.warning("No synthetic videos found in data/synthetic/. Run generate_synthetic_data.py.")
    elif source_mode == "Upload Video":
        uploaded = st.file_uploader("Upload MP4 / AVI / MOV", type=["mp4", "avi", "mov", "mkv"])
        if uploaded is not None:
            safe_name = Path(uploaded.name).name
            file_sig = (safe_name, uploaded.size)
            tmp_dir = Path(tempfile.gettempdir()) / "guardex_uploads"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = tmp_dir / safe_name
            if st.session_state.get("uploaded_file_sig") != file_sig or not tmp_path.exists():
                tmp_path.write_bytes(uploaded.getvalue())
                st.session_state["uploaded_file_sig"] = file_sig
            st.session_state["uploaded_tmp_path"] = str(tmp_path)
        selected_source = st.session_state.get("uploaded_tmp_path")
    elif source_mode == "Local File Path":
        selected_source = st.text_input(
            "Video File Path",
            value=str(PROJECT_ROOT / "data" / "synthetic" / "scenario_1_normal.mp4"),
        )
    else:
        selected_source = int(st.number_input("Webcam Device Index", min_value=0, max_value=10, value=0, step=1))

    col_start, col_stop = st.columns(2)
    with col_start:
        start_clicked = st.button("Start", type="primary", width="stretch")
    with col_stop:
        stop_clicked = st.button("Stop", width="stretch")

    if stop_clicked:
        st.session_state["running"] = False
        st.session_state["status_message"] = "Processing stopped by operator."

    st.divider()
    st.subheader("Detection & Edge Compute")
    device_choice = st.selectbox("Compute Device", ["auto", "cuda", "cpu"], index=0)
    model_path_input = st.text_input(
        "Model Weights (.pt / .onnx)",
        value=str(settings["detection"].get("model_path", "models/yolo11n.pt")),
        help="Default yolo11n.pt (5.4 MB) is optimized for edge real-time inference; specify custom .pt/.onnx weights if needed.",
    )
    conf_thresh = st.slider("Detection Confidence", 0.10, 0.90, float(settings["detection"]["confidence_threshold"]), 0.05)
    imgsz_choice = st.selectbox("Model Input Resolution", [320, 416, 480, 640], index=3)
    filter_to_belt = st.checkbox(
        "Filter Detections to Belt ROI",
        value=bool(settings["detection"].get("filter_to_belt_roi", True)),
        help="Ignore background clutter and off-belt objects outside the configured belt ROI.",
    )
    parcel_fallback = st.checkbox(
        "Generic Parcel Fallback (MOG2 in Belt ROI)",
        value=bool(settings["detection"].get("enable_parcel_fallback", False)),
        help="Lightweight CPU foreground fallback for unlabeled cardboard cartons not in COCO-80.",
    )
    st.caption("Inference Stride: fixed at 1 frame (stride > 1 disabled to preserve speed & belt masking accuracy).")

    st.divider()
    st.subheader("Counting Line (Normalized)")
    default_line = settings["counting"]["line_normalized"]
    line_preset = st.selectbox(
        "Belt Flow Preset",
        ["Horizontal Belt (Vertical Line)", "Vertical Belt (Horizontal Line)", "Custom Sliders"],
        index=0,
    )
    if line_preset == "Horizontal Belt (Vertical Line)":
        line_x1, line_y1, line_x2, line_y2 = [float(v) for v in default_line]
    elif line_preset == "Vertical Belt (Horizontal Line)":
        line_x1, line_y1, line_x2, line_y2 = 0.15, 0.55, 0.85, 0.55
    else:
        line_x1 = st.slider("Line Start X", 0.05, 0.95, float(default_line[0]), 0.01)
        line_y1 = st.slider("Line Start Y", 0.05, 0.95, float(default_line[1]), 0.01)
        line_x2 = st.slider("Line End X", 0.05, 0.95, float(default_line[2]), 0.01)
        line_y2 = st.slider("Line End Y", 0.05, 0.95, float(default_line[3]), 0.01)
    count_dir = st.selectbox("Crossing Direction", ["both", "negative", "positive"], index=0)

    st.divider()
    st.subheader("Belt ROI & Optical Flow")
    belt_method = st.selectbox("Belt Speed Method", ["lucas_kanade", "farneback", "marker"], index=0)
    roi_shape = st.radio("Belt ROI Shape", ["Rectangle (Sliders)", "4-Point Polygon (Angled Belt)"], index=0)
    default_roi = settings["belt_speed"]["roi_normalized"]
    roi_polygon_norm: Any = None
    if roi_shape == "Rectangle (Sliders)":
        roi_x = st.slider("ROI X", 0.0, 0.8, float(default_roi[0]), 0.02)
        roi_y = st.slider("ROI Y", 0.0, 0.8, float(default_roi[1]), 0.02)
        roi_w = st.slider("ROI Width", 0.1, 1.0, float(default_roi[2]), 0.02)
        roi_h = st.slider("ROI Height", 0.1, 1.0, float(default_roi[3]), 0.02)
    else:
        roi_x, roi_y, roi_w, roi_h = [float(v) for v in default_roi]
        poly_preset = st.selectbox(
            "Polygon Preset",
            ["Angled Side-View Conveyor", "Perspective Top-Down Belt", "Custom 4 Corners"],
            index=0,
        )
        if poly_preset == "Angled Side-View Conveyor":
            roi_polygon_norm = [[0.06, 0.23], [0.98, 0.46], [0.98, 0.73], [0.06, 0.37]]
        elif poly_preset == "Perspective Top-Down Belt":
            roi_polygon_norm = [[0.10, 0.24], [0.93, 0.22], [0.96, 0.78], [0.06, 0.80]]
        else:
            c1x = st.slider("Top-Left X", 0.0, 1.0, 0.06, 0.01)
            c1y = st.slider("Top-Left Y", 0.0, 1.0, 0.23, 0.01)
            c2x = st.slider("Top-Right X", 0.0, 1.0, 0.98, 0.01)
            c2y = st.slider("Top-Right Y", 0.0, 1.0, 0.46, 0.01)
            c3x = st.slider("Bottom-Right X", 0.0, 1.0, 0.98, 0.01)
            c3y = st.slider("Bottom-Right Y", 0.0, 1.0, 0.73, 0.01)
            c4x = st.slider("Bottom-Left X", 0.0, 1.0, 0.06, 0.01)
            c4y = st.slider("Bottom-Left Y", 0.0, 1.0, 0.37, 0.01)
            roi_polygon_norm = [[c1x, c1y], [c2x, c2y], [c3x, c3y], [c4x, c4y]]

    st.divider()
    st.subheader("Spatial Calibration")
    cal_mode = st.selectbox("Calibration Mode", ["manual", "reference", "uncalibrated"], index=0)
    if cal_mode == "manual":
        ppm_val = st.number_input("Pixels per Meter", min_value=10.0, max_value=5000.0, value=float(cal_cfg.get("pixels_per_meter", 278.29)), step=10.0)
        active_calibrator = Calibrator.from_manual(pixels_per_meter=ppm_val)
    elif cal_mode == "reference":
        ref_x1 = st.number_input("Ref Point 1 X (px)", value=200.0)
        ref_y1 = st.number_input("Ref Point 1 Y (px)", value=270.0)
        ref_x2 = st.number_input("Ref Point 2 X (px)", value=478.29)
        ref_y2 = st.number_input("Ref Point 2 Y (px)", value=270.0)
        ref_dist = st.number_input("Known Physical Distance (m)", min_value=0.05, max_value=50.0, value=1.0, step=0.05)
        active_calibrator = Calibrator.from_reference((ref_x1, ref_y1), (ref_x2, ref_y2), ref_dist)
    else:
        active_calibrator = Calibrator.uncalibrated()
    st.caption(active_calibrator.describe())

# ---------------- Top KPI Row ----------------
kpi_cols = st.columns(6)
kpi_placeholders = [col.empty() for col in kpi_cols]

# ---------------- Main Display Area ----------------
video_col, stats_col = st.columns([1.85, 1.0])
with video_col:
    status_box = st.empty()
    frame_placeholder = st.empty()
with stats_col:
    st.subheader("Recent Counting & Belt Events")
    events_placeholder = st.empty()
    st.subheader("Active Tracked Objects")
    tracks_placeholder = st.empty()

chart_col1, chart_col2, chart_col3 = st.columns(3)
chart_ph1 = chart_col1.empty()
chart_ph2 = chart_col2.empty()
chart_ph3 = chart_col3.empty()


def _render_analytics_views(is_calibrated: bool) -> None:
    seq = int(st.session_state.get("_chart_seq", 0)) + 1
    st.session_state["_chart_seq"] = seq
    hist_df = pd.DataFrame(st.session_state["history_rows"][-MAX_HISTORY_ROWS:])
    obj_df = pd.DataFrame(st.session_state["object_speed_rows"][-MAX_OBJECT_SPEED_ROWS:])
    chart_ph1.plotly_chart(build_count_chart(hist_df), width="stretch", key=f"count_chart_{seq}")
    chart_ph2.plotly_chart(build_speed_chart(hist_df, is_calibrated=is_calibrated), width="stretch", key=f"speed_chart_{seq}")
    chart_ph3.plotly_chart(build_object_history_chart(obj_df, is_calibrated=is_calibrated), width="stretch", key=f"obj_history_chart_{seq}")

    events = st.session_state["counting_events"][-12:]
    if events:
        events_placeholder.dataframe(pd.DataFrame(events)[::-1], width="stretch", hide_index=True)
    else:
        events_placeholder.info("No line crossings recorded yet.")


if start_clicked:
    if selected_source is None:
        st.error("Please select or upload a valid video source before starting.")
    else:
        st.session_state["running"] = True
        st.session_state["history_rows"] = []
        st.session_state["object_speed_rows"] = []
        st.session_state["counting_events"] = []
        st.session_state["status_message"] = f"Initializing pipeline on {device_choice.upper()}..."

if st.session_state["running"] and selected_source is not None:
    runtime_settings: Dict[str, Any] = {
        **settings,
        "system": {**settings.get("system", {}), "device": device_choice},
        "detection": {
            **settings.get("detection", {}),
            "model_path": model_path_input.strip() or str(settings["detection"].get("model_path", "models/yolo11n.pt")),
            "confidence_threshold": conf_thresh,
            "input_resolution": [imgsz_choice, imgsz_choice],
            "inference_stride": 1,
            "filter_to_belt_roi": filter_to_belt,
            "enable_parcel_fallback": parcel_fallback,
        },
        "counting": {
            **settings.get("counting", {}),
            "line_normalized": [line_x1, line_y1, line_x2, line_y2],
            "direction": count_dir,
        },
        "belt_speed": {
            **settings.get("belt_speed", {}),
            "method": belt_method,
            "roi_normalized": [roi_x, roi_y, roi_w, roi_h],
            "roi_polygon_normalized": roi_polygon_norm,
        },
    }

    target_w = int(runtime_settings["processing"]["target_width"])
    target_h = int(runtime_settings["processing"]["target_height"])

    det_cfg = runtime_settings["detection"]
    cached_model, cached_dev_info = get_cached_yolo_model(
        model_path=str(det_cfg.get("model_path", "models/yolo11n.pt")),
        model_name=str(det_cfg.get("model_name", "yolo11n.pt")),
        device=device_choice,
    )
    session_detector = ObjectDetector(
        confidence_threshold=float(det_cfg["confidence_threshold"]),
        iou_threshold=float(det_cfg.get("iou_threshold", 0.45)),
        input_resolution=det_cfg["input_resolution"],
        target_classes=det_cfg.get("target_classes", []),
        excluded_classes=det_cfg.get("excluded_classes", ["person"]),
        max_detections=int(det_cfg.get("max_detections", 50)),
        half_precision=bool(det_cfg.get("half_precision", False)),
        agnostic_nms_iou=float(det_cfg.get("agnostic_nms_iou", 0.55)),
        containment_thresh=float(det_cfg.get("containment_thresh", 0.72)),
        model=cached_model,
        device_info=cached_dev_info,
    )

    processor = VideoProcessor(
        settings=runtime_settings,
        calibrator=active_calibrator,
        frame_size=(target_w, target_h),
        detector=session_detector,
    )

    last_preview_refresh = 0.0
    last_kpi_refresh = 0.0
    last_chart_refresh = 0.0
    last_table_refresh = 0.0
    last_res = None
    last_jpg_bytes = None

    with VideoSource(selected_source, target_size=(target_w, target_h), use_threading=True) as source:
        if not source.is_opened:
            st.session_state["running"] = False
            st.error(source.disconnect_reason or "Unable to open selected video source.")
        else:
            status_box.info(f"Running on `{processor.detector.device_info.device}` | {active_calibrator.describe()}")
            while st.session_state["running"]:
                pkt = source.read()
                if pkt is None:
                    st.session_state["running"] = False
                    st.session_state["status_message"] = source.disconnect_reason or "Stream finished."
                    break

                res = processor.process_frame(pkt.frame, pkt.frame_index, pkt.timestamp_sec)
                last_res = res

                snapshot = {
                    "total_passed": res.total_passed,
                    "visible_count": res.visible_count,
                    "avg_object_speed_mps": res.avg_object_speed_mps,
                    "avg_object_speed_px_per_sec": res.avg_object_speed_px_per_sec,
                    "belt_reliable": res.belt_speed.is_reliable,
                    "belt_stopped": res.belt_speed.is_stopped,
                    "belt_speed_mps": res.belt_speed.speed_mps,
                    "belt_speed_px_per_sec": res.belt_speed.speed_px_per_sec,
                    "belt_reason": res.belt_speed.status_reason,
                    "processing_fps": res.processing_fps,
                    "inference_latency_ms": res.inference_latency_ms,
                    "avg_confidence": res.avg_confidence,
                    "is_calibrated": active_calibrator.is_calibrated,
                    "device": res.device,
                }
                st.session_state["last_snapshot"] = snapshot

                hist_buf = st.session_state["history_rows"]
                hist_buf.append(
                    {
                        "timestamp_sec": round(res.timestamp_sec, 3),
                        "total_passed": res.total_passed,
                        "visible_count": res.visible_count,
                        "avg_object_speed_mps": res.avg_object_speed_mps,
                        "avg_object_speed_px_per_sec": res.avg_object_speed_px_per_sec,
                        "belt_speed_mps": res.belt_speed.speed_mps if res.belt_speed.is_reliable else None,
                        "belt_speed_px_per_sec": res.belt_speed.speed_px_per_sec if res.belt_speed.is_reliable else None,
                    }
                )
                if len(hist_buf) > MAX_HISTORY_ROWS:
                    del hist_buf[: len(hist_buf) - MAX_HISTORY_ROWS]

                obj_buf = st.session_state["object_speed_rows"]
                for tid, est in res.object_speeds.items():
                    if est.is_stable:
                        obj_buf.append(
                            {
                                "timestamp_sec": round(res.timestamp_sec, 3),
                                "track_id": tid,
                                "speed_mps": est.speed_mps,
                                "speed_px_per_sec": est.speed_px_per_sec,
                            }
                        )
                if len(obj_buf) > MAX_OBJECT_SPEED_ROWS:
                    del obj_buf[: len(obj_buf) - MAX_OBJECT_SPEED_ROWS]

                evt_buf = st.session_state["counting_events"]
                for ev in res.new_counting_events:
                    evt_buf.append(
                        {
                            "Time (s)": round(ev.timestamp_sec, 2),
                            "Track ID": ev.track_id,
                            "Class": ev.class_name,
                            "Direction": ev.direction,
                        }
                    )
                if len(evt_buf) > MAX_COUNTING_EVENTS:
                    del evt_buf[: len(evt_buf) - MAX_COUNTING_EVENTS]

                now = time.perf_counter()
                if (now - last_kpi_refresh) >= KPI_REFRESH_INTERVAL_SEC or res.new_counting_events:
                    last_kpi_refresh = now
                    render_top_metrics(kpi_placeholders, snapshot)

                if (now - last_preview_refresh) >= PREVIEW_REFRESH_INTERVAL_SEC or res.new_counting_events:
                    last_preview_refresh = now
                    ok_jpg, jpg_buf = cv2.imencode(".jpg", res.annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                    if ok_jpg:
                        last_jpg_bytes = jpg_buf.tobytes()
                        st.session_state["last_frame_jpg"] = last_jpg_bytes
                        frame_placeholder.image(last_jpg_bytes, width="stretch")

                if (now - last_table_refresh) >= TABLE_REFRESH_INTERVAL_SEC or res.new_counting_events:
                    last_table_refresh = now
                    track_rows: List[Dict[str, Any]] = []
                    for tr in res.tracks:
                        est = res.object_speeds.get(tr.track_id)
                        track_rows.append(
                            {
                                "ID": tr.track_id,
                                "Class": tr.class_name,
                                "Conf": round(tr.confidence, 2),
                                "m/s": round(est.speed_mps, 2) if (est and est.speed_mps is not None and est.is_stable) else None,
                                "px/s": round(est.speed_px_per_sec, 1) if (est and est.is_stable) else None,
                                "State": "STOP" if (est and est.is_stopped) else ("TRACK" if (est and est.is_stable) else "WARM"),
                            }
                        )
                    if track_rows:
                        tracks_placeholder.dataframe(pd.DataFrame(track_rows), width="stretch", hide_index=True)
                    else:
                        tracks_placeholder.info("No objects currently visible on belt.")

                if (now - last_chart_refresh) >= CHART_REFRESH_INTERVAL_SEC:
                    last_chart_refresh = now
                    _render_analytics_views(is_calibrated=active_calibrator.is_calibrated)

            # Flush final frame and KPIs cleanly at stream end
            if last_res is not None:
                render_top_metrics(kpi_placeholders, st.session_state["last_snapshot"])
                ok_jpg, jpg_buf = cv2.imencode(".jpg", last_res.annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_jpg:
                    last_jpg_bytes = jpg_buf.tobytes()
                    st.session_state["last_frame_jpg"] = last_jpg_bytes
                    frame_placeholder.image(last_jpg_bytes, width="stretch")
            status_box.success(st.session_state["status_message"])
            _render_analytics_views(is_calibrated=active_calibrator.is_calibrated)
else:
    if source_mode in {"Upload Video", "Local File Path"} and cal_mode == "manual" and abs(ppm_val - 278.29) < 0.5:
        status_box.warning(
            f"{st.session_state['status_message']} | Note: Using default synthetic scale (278.29 px/m). "
            "Switch Calibration Mode to 'reference' or 'uncalibrated' for custom camera footage."
        )
    else:
        status_box.info(st.session_state["status_message"])

    if st.session_state["last_snapshot"]:
        render_top_metrics(kpi_placeholders, st.session_state["last_snapshot"])
    else:
        render_top_metrics(kpi_placeholders, {"is_calibrated": active_calibrator.is_calibrated})

    show_setup_preview = (
        isinstance(selected_source, str)
        and Path(selected_source).exists()
        and (st.session_state["last_frame_jpg"] is None or not st.session_state["last_snapshot"])
    )
    if show_setup_preview:
        prev_w = int(settings["processing"]["target_width"])
        prev_h = int(settings["processing"]["target_height"])
        f0 = load_preview_frame_bgr(str(selected_source), prev_w, prev_h)
        if f0 is not None:
            setup_jpg = render_setup_preview_jpg(
                f0,
                [line_x1, line_y1, line_x2, line_y2],
                [roi_x, roi_y, roi_w, roi_h],
                roi_polygon_norm,
                count_dir,
            )
            if setup_jpg is not None:
                frame_placeholder.image(setup_jpg, width="stretch")
            else:
                frame_placeholder.info("Live processed video feed will appear here when Start is pressed.")
        else:
            frame_placeholder.info("Live processed video feed will appear here when Start is pressed.")
    elif st.session_state["last_frame_jpg"] is not None:
        frame_placeholder.image(st.session_state["last_frame_jpg"], width="stretch")
    else:
        frame_placeholder.info("Live processed video feed will appear here when Start is pressed.")

    _render_analytics_views(is_calibrated=active_calibrator.is_calibrated)
