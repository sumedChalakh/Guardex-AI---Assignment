"""Reusable industrial UI components and telemetry charts for the Streamlit dashboard."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def inject_industrial_css() -> None:
    """Apply clean dark industrial monitoring styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0d1117;
            color: #e6edf3;
        }
        div[data-testid="stMetric"] {
            background-color: #161b22;
            border: 1px solid #30363d;
            border-radius: 8px;
            padding: 10px 14px;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.78rem;
            color: #8b949e;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.45rem;
            font-weight: 700;
            color: #f0f6fc;
        }
        .status-badge {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
        }
        .badge-ok { background: #133929; color: #3fb950; border: 1px solid #238636; }
        .badge-warn { background: #3b2a10; color: #d29922; border: 1px solid #9e6a03; }
        .badge-err { background: #3e171a; color: #f85149; border: 1px solid #da3633; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_top_metrics(metrics_placeholders: List[Any], snapshot: Dict[str, Any]) -> None:
    """Populate the 6 top telemetry KPI cards from real pipeline calculations."""
    passed = snapshot.get("total_passed", 0)
    visible = snapshot.get("visible_count", 0)
    is_cal = snapshot.get("is_calibrated", False)

    avg_obj_mps = snapshot.get("avg_object_speed_mps")
    avg_obj_px = snapshot.get("avg_object_speed_px_per_sec", 0.0)
    if is_cal and avg_obj_mps is not None:
        obj_val = f"{avg_obj_mps:.2f} m/s"
        obj_delta = f"{avg_obj_mps * 60.0:.1f} m/min"
    else:
        obj_val = f"{avg_obj_px:.0f} px/s"
        obj_delta = "Uncalibrated"

    belt_rel = snapshot.get("belt_reliable", False)
    belt_stopped = snapshot.get("belt_stopped", False)
    belt_mps = snapshot.get("belt_speed_mps")
    belt_px = snapshot.get("belt_speed_px_per_sec")
    belt_reason = snapshot.get("belt_reason", "n/a")

    if not belt_rel:
        belt_val = "UNRELIABLE"
        belt_delta = belt_reason
    elif belt_stopped:
        belt_val = "0.00 m/s" if is_cal else "0 px/s"
        belt_delta = "Belt Stopped"
    elif is_cal and belt_mps is not None:
        belt_val = f"{belt_mps:.2f} m/s"
        belt_delta = f"{belt_mps * 60.0:.1f} m/min"
    else:
        belt_val = f"{(belt_px or 0.0):.0f} px/s"
        belt_delta = "Uncalibrated"

    fps = snapshot.get("processing_fps", 0.0)
    inf_ms = snapshot.get("inference_latency_ms", 0.0)
    conf = snapshot.get("avg_confidence", 0.0)

    metrics_placeholders[0].metric("Objects Passed", f"{passed}")
    metrics_placeholders[1].metric("Visible on Belt", f"{visible}")
    metrics_placeholders[2].metric("Object Speed", obj_val, delta=obj_delta)
    metrics_placeholders[3].metric("Belt Speed", belt_val, delta=belt_delta)
    metrics_placeholders[4].metric("Processing FPS", f"{fps:.1f}", delta=f"Inf: {inf_ms:.1f} ms")
    metrics_placeholders[5].metric("Confidence", f"{conf:.2f}", delta=snapshot.get("device", "cpu").upper())


def build_count_chart(history_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if not history_df.empty:
        fig.add_trace(
            go.Scatter(
                x=history_df["timestamp_sec"],
                y=history_df["total_passed"],
                mode="lines",
                name="Total Passed",
                line=dict(color="#39d353", width=2.5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=history_df["timestamp_sec"],
                y=history_df["visible_count"],
                mode="lines",
                name="Visible on Belt",
                line=dict(color="#58a6ff", width=1.8, dash="dot"),
            )
        )
    fig.update_layout(
        title="Object Count Over Time",
        xaxis_title="Time (s)",
        yaxis_title="Count",
        template="plotly_dark",
        height=270,
        margin=dict(l=40, r=15, t=40, b=35),
        paper_bgcolor="#161b22",
        plot_bgcolor="#0d1117",
    )
    return fig


def build_speed_chart(history_df: pd.DataFrame, is_calibrated: bool) -> go.Figure:
    fig = go.Figure()
    unit = "m/s" if is_calibrated else "px/s"
    obj_col = "avg_object_speed_mps" if is_calibrated else "avg_object_speed_px_per_sec"
    belt_col = "belt_speed_mps" if is_calibrated else "belt_speed_px_per_sec"

    if not history_df.empty:
        fig.add_trace(
            go.Scatter(
                x=history_df["timestamp_sec"],
                y=history_df[belt_col],
                mode="lines",
                name=f"Independent Belt Speed ({unit})",
                line=dict(color="#3fb950", width=2.5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=history_df["timestamp_sec"],
                y=history_df[obj_col],
                mode="lines",
                name=f"Avg Object Speed ({unit})",
                line=dict(color="#f0883e", width=2.0),
            )
        )
    fig.update_layout(
        title=f"Conveyor Belt vs. Object Speed ({unit})",
        xaxis_title="Time (s)",
        yaxis_title=f"Speed ({unit})",
        template="plotly_dark",
        height=270,
        margin=dict(l=40, r=15, t=40, b=35),
        paper_bgcolor="#161b22",
        plot_bgcolor="#0d1117",
    )
    return fig


def build_object_history_chart(obj_speed_df: pd.DataFrame, is_calibrated: bool) -> go.Figure:
    fig = go.Figure()
    unit = "m/s" if is_calibrated else "px/s"
    col = "speed_mps" if is_calibrated else "speed_px_per_sec"

    if not obj_speed_df.empty:
        for tid, grp in obj_speed_df.groupby("track_id"):
            fig.add_trace(
                go.Scatter(
                    x=grp["timestamp_sec"],
                    y=grp[col],
                    mode="lines",
                    name=f"ID #{tid}",
                )
            )
    fig.update_layout(
        title=f"Individual Tracked Object Speed History ({unit})",
        xaxis_title="Time (s)",
        yaxis_title=f"Speed ({unit})",
        template="plotly_dark",
        height=270,
        margin=dict(l=40, r=15, t=40, b=35),
        paper_bgcolor="#161b22",
        plot_bgcolor="#0d1117",
    )
    return fig
