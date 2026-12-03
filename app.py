"""SentinelNOC — Predictive Data Center & Network Downtime Monitor Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.predictor import DowntimePredictor, FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parent
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"

STATUS_COLORS: dict[str, str] = {
    "Normal": "#10B981",
    "Warning": "#F59E0B",
    "Critical": "#EF4444",
}

STATUS_PRIORITY: dict[str, int] = {
    "Critical": 0,
    "Warning": 1,
    "Normal": 2,
}

SLIDER_CONFIG: dict[str, dict[str, Any]] = {
    "cpu_usage_pct": {
        "label": "CPU Usage (%)",
        "min": 10.0,
        "max": 100.0,
        "step": 0.5,
        "format": "%.1f",
        "help": "Aggregate compute utilization across ICCC host nodes.",
    },
    "memory_usage_pct": {
        "label": "Memory Usage (%)",
        "min": 15.0,
        "max": 100.0,
        "step": 0.5,
        "format": "%.1f",
        "help": "RAM & VMS frame-buffer allocation across cluster hosts.",
    },
    "server_temp_c": {
        "label": "Server Rack Temperature (°C)",
        "min": 22.0,
        "max": 95.0,
        "step": 0.5,
        "format": "%.1f",
        "help": "Rack exhaust/die temperature correlated with CPU & CRAC cooling.",
    },
    "bandwidth_util_pct": {
        "label": "Uplink Bandwidth Utilization (%)",
        "min": 5.0,
        "max": 100.0,
        "step": 0.5,
        "format": "%.1f",
        "help": "Core fiber aggregation utilization (spikes packet drop > 85%).",
    },
    "packet_loss_pct": {
        "label": "Packet Loss (%)",
        "min": 0.0,
        "max": 15.0,
        "step": 0.05,
        "format": "%.2f",
        "help": "Ingress RTSP & telemetry packet drop rate across uplinks.",
    },
    "network_latency_ms": {
        "label": "Network Latency (ms)",
        "min": 1.0,
        "max": 350.0,
        "step": 1.0,
        "format": "%.1f",
        "help": "End-to-end RTT between field surveillance edge and ICCC core.",
    },
    "active_camera_streams": {
        "label": "Active Camera Streams (RTSP)",
        "min": 50,
        "max": 2500,
        "step": 10,
        "format": "%d",
        "help": "Concurrent live Smart City CCTV/ANPR RTSP streams ingested.",
    },
    "ups_load_pct": {
        "label": "UPS Load (%)",
        "min": 15.0,
        "max": 100.0,
        "step": 0.5,
        "format": "%.1f",
        "help": "Data center uninterruptible power supply load percentage.",
    },
}

SCENARIO_PRESETS: dict[str, dict[str, float | int]] = {
    "Normal Operation": {
        "cpu_usage_pct": 32.0,
        "memory_usage_pct": 40.0,
        "server_temp_c": 38.5,
        "bandwidth_util_pct": 34.0,
        "packet_loss_pct": 0.15,
        "network_latency_ms": 18.0,
        "active_camera_streams": 620,
        "ups_load_pct": 36.0,
    },
    "Cooling / Thermal Spike": {
        "cpu_usage_pct": 84.0,
        "memory_usage_pct": 74.0,
        "server_temp_c": 85.5,
        "bandwidth_util_pct": 58.0,
        "packet_loss_pct": 0.70,
        "network_latency_ms": 54.0,
        "active_camera_streams": 1480,
        "ups_load_pct": 81.0,
    },
    "Fiber Congestion & Packet Drop": {
        "cpu_usage_pct": 68.0,
        "memory_usage_pct": 71.0,
        "server_temp_c": 59.0,
        "bandwidth_util_pct": 94.5,
        "packet_loss_pct": 8.40,
        "network_latency_ms": 245.0,
        "active_camera_streams": 1980,
        "ups_load_pct": 69.0,
    },
    "Peak Event Surge (2,000+ Cameras)": {
        "cpu_usage_pct": 93.0,
        "memory_usage_pct": 91.5,
        "server_temp_c": 81.0,
        "bandwidth_util_pct": 92.0,
        "packet_loss_pct": 6.20,
        "network_latency_ms": 195.0,
        "active_camera_streams": 2360,
        "ups_load_pct": 89.5,
    },
}


st.set_page_config(
    page_title="SentinelNOC | Predictive Downtime Monitor",
    layout="wide",
)


def inject_noc_styles() -> None:
    """Apply dark NOC Command Center styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0B1120;
            color: #F8FAFC;
        }
        .noc-header {
            background: linear-gradient(135deg, #111827 0%, #0F172A 65%, #064E3B 100%);
            border: 1px solid rgba(16, 185, 129, 0.35);
            border-radius: 14px;
            padding: 1.25rem 1.6rem;
            margin-bottom: 1.15rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
        }
        .noc-title {
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            color: #F8FAFC;
            margin: 0;
        }
        .noc-title span {
            color: #10B981;
        }
        .noc-subtitle {
            color: #94A3B8;
            font-size: 0.95rem;
            margin-top: 0.25rem;
        }
        .noc-pill {
            background-color: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.45);
            color: #6EE7B7;
            padding: 0.45rem 0.9rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            white-space: nowrap;
        }
        .status-banner {
            border-radius: 12px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .status-normal {
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid #10B981;
            border-left: 6px solid #10B981;
        }
        .status-warning {
            background: rgba(245, 158, 11, 0.15);
            border: 1px solid #F59E0B;
            border-left: 6px solid #F59E0B;
        }
        .status-critical {
            background: rgba(239, 68, 68, 0.16);
            border: 1px solid #EF4444;
            border-left: 6px solid #EF4444;
        }
        .status-label {
            font-size: 1.35rem;
            font-weight: 800;
            letter-spacing: 0.03em;
            margin: 0;
        }
        .status-desc {
            color: #CBD5E1;
            font-size: 0.92rem;
            margin-top: 0.2rem;
        }
        .noc-card {
            background-color: #111827;
            border: 1px solid #1F2937;
            border-radius: 12px;
            padding: 1.15rem 1.35rem;
            margin-top: 0.5rem;
        }
        .noc-card h4 {
            color: #F8FAFC;
            margin-top: 0;
            margin-bottom: 0.75rem;
            font-size: 1.05rem;
        }
        .badge-violation {
            display: inline-block;
            background: rgba(239, 68, 68, 0.14);
            border: 1px solid rgba(239, 68, 68, 0.45);
            color: #FCA5A5;
            border-radius: 6px;
            padding: 0.22rem 0.6rem;
            margin: 0.2rem 0.35rem 0.2rem 0;
            font-size: 0.84rem;
            font-family: monospace;
        }
        .badge-ok {
            display: inline-block;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.45);
            color: #6EE7B7;
            border-radius: 6px;
            padding: 0.25rem 0.65rem;
            font-size: 0.86rem;
        }
        div[data-testid="stMetric"] {
            background-color: #111827;
            border: 1px solid #1F2937;
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_predictor() -> DowntimePredictor:
    """Load the serialized SentinelNOC model pipeline once per server session."""
    return DowntimePredictor()


@st.cache_data
def load_metrics() -> dict[str, Any]:
    """Load model evaluation metrics exported during training."""
    if not METRICS_PATH.exists():
        raise FileNotFoundError(f"Metrics file not found at {METRICS_PATH}")
    with METRICS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def generate_sample_noc_logs(n_rows: int = 50, seed: int = 42) -> pd.DataFrame:
    """Build a deterministic 50-row sample NOC CSV mixing Normal, Warning, and Critical nodes."""
    rng = np.random.default_rng(seed)
    n_normal = 26
    n_warning = 14
    n_critical = n_rows - n_normal - n_warning

    rows: list[dict[str, Any]] = []

    def _add_rows(count: int, profile: str) -> None:
        for _ in range(count):
            if profile == "normal":
                row = {
                    "cpu_usage_pct": rng.uniform(18, 52),
                    "memory_usage_pct": rng.uniform(24, 58),
                    "server_temp_c": rng.uniform(30, 50),
                    "bandwidth_util_pct": rng.uniform(16, 55),
                    "packet_loss_pct": rng.uniform(0.0, 0.45),
                    "network_latency_ms": rng.uniform(5, 36),
                    "active_camera_streams": int(rng.integers(180, 1150)),
                    "ups_load_pct": rng.uniform(22, 54),
                }
            elif profile == "warning":
                row = {
                    "cpu_usage_pct": rng.uniform(66, 82),
                    "memory_usage_pct": rng.uniform(68, 84),
                    "server_temp_c": rng.uniform(58, 72),
                    "bandwidth_util_pct": rng.uniform(70, 86),
                    "packet_loss_pct": rng.uniform(0.9, 2.8),
                    "network_latency_ms": rng.uniform(65, 130),
                    "active_camera_streams": int(rng.integers(1450, 1980)),
                    "ups_load_pct": rng.uniform(66, 82),
                }
            else:
                row = {
                    "cpu_usage_pct": rng.uniform(84, 99),
                    "memory_usage_pct": rng.uniform(84, 98),
                    "server_temp_c": rng.uniform(76, 94),
                    "bandwidth_util_pct": rng.uniform(87, 99.5),
                    "packet_loss_pct": rng.uniform(3.8, 13.5),
                    "network_latency_ms": rng.uniform(155, 330),
                    "active_camera_streams": int(rng.integers(2050, 2490)),
                    "ups_load_pct": rng.uniform(82, 98),
                }
            rows.append(row)

    _add_rows(n_normal, "normal")
    _add_rows(n_warning, "warning")
    _add_rows(n_critical, "critical")

    order = rng.permutation(len(rows))
    shuffled = [rows[idx] for idx in order]

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(shuffled, start=1):
        records.append(
            {
                "node_id": f"ICCC-NODE-{idx:03d}",
                "cpu_usage_pct": round(float(item["cpu_usage_pct"]), 2),
                "memory_usage_pct": round(float(item["memory_usage_pct"]), 2),
                "server_temp_c": round(float(item["server_temp_c"]), 2),
                "bandwidth_util_pct": round(float(item["bandwidth_util_pct"]), 2),
                "packet_loss_pct": round(float(item["packet_loss_pct"]), 2),
                "network_latency_ms": round(float(item["network_latency_ms"]), 2),
                "active_camera_streams": int(item["active_camera_streams"]),
                "ups_load_pct": round(float(item["ups_load_pct"]), 2),
            }
        )
    return pd.DataFrame(records)


def initialize_simulator_state() -> None:
    """Seed Streamlit session_state with initial slider values before widgets render."""
    default_preset = "Normal Operation"
    if "active_preset" not in st.session_state:
        st.session_state["active_preset"] = default_preset
    for col, val in SCENARIO_PRESETS[default_preset].items():
        if col not in st.session_state:
            st.session_state[col] = val


def apply_preset(preset_name: str) -> None:
    """Callback updating all telemetry slider keys safely prior to rerun."""
    st.session_state["active_preset"] = preset_name
    for col, val in SCENARIO_PRESETS[preset_name].items():
        st.session_state[col] = val


def build_risk_gauge(risk_score: float, status: str) -> go.Figure:
    """Create a dark-themed Plotly Risk Score gauge (0-100)."""
    accent = STATUS_COLORS[status]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score,
            number={"suffix": " / 100", "font": {"size": 34, "color": "#F8FAFC"}},
            title={"text": "Composite Downtime Risk Score", "font": {"size": 16, "color": "#CBD5E1"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B", "tickfont": {"color": "#94A3B8"}},
                "bar": {"color": accent, "thickness": 0.32},
                "bgcolor": "#0F172A",
                "borderwidth": 1,
                "bordercolor": "#1E293B",
                "steps": [
                    {"range": [0, 35], "color": "rgba(16, 185, 129, 0.16)"},
                    {"range": [35, 70], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [70, 100], "color": "rgba(239, 68, 68, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": "#F8FAFC", "width": 3},
                    "thickness": 0.78,
                    "value": risk_score,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font={"color": "#F8FAFC"},
        height=300,
        margin={"l": 24, "r": 24, "t": 54, "b": 16},
    )
    return fig


def build_probability_chart(probabilities: dict[str, float]) -> go.Figure:
    """Create a horizontal Plotly bar chart of class probabilities."""
    ordered_classes = ["Critical", "Warning", "Normal"]
    values = [probabilities[cls_name] * 100.0 for cls_name in ordered_classes]
    colors = [STATUS_COLORS[cls_name] for cls_name in ordered_classes]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=ordered_classes,
            orientation="h",
            marker={"color": colors, "line": {"width": 0}},
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont={"color": "#F8FAFC", "size": 13},
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": "Class Probability Distribution", "font": {"size": 16, "color": "#CBD5E1"}},
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font={"color": "#F8FAFC"},
        height=300,
        margin={"l": 20, "r": 46, "t": 54, "b": 24},
        xaxis={
            "range": [0, 112],
            "title": "Probability (%)",
            "gridcolor": "#1E293B",
            "zerolinecolor": "#334155",
        },
        yaxis={"title": "", "gridcolor": "#1E293B"},
    )
    return fig


def render_status_banner(prediction: dict[str, Any]) -> None:
    """Render the colour-coded NOC prediction banner."""
    status = prediction["predicted_status"]
    risk_score = prediction["risk_score"]
    confidence = prediction["probabilities"][status] * 100.0

    banner_meta = {
        "Normal": (
            "status-normal",
            "#10B981",
            "HEALTHY — NOMINAL OPERATION",
            "All ICCC compute, thermal, power, and surveillance transport metrics are within safe thresholds.",
        ),
        "Warning": (
            "status-warning",
            "#F59E0B",
            "WARNING — DEGRADATION DETECTED",
            "Telemetry shows elevated stress or approaching thresholds; schedule preventive NOC mitigation.",
        ),
        "Critical": (
            "status-critical",
            "#EF4444",
            "CRITICAL FAILURE RISK — IMMEDIATE ACTION REQUIRED",
            "Compound outage conditions detected across ICCC infrastructure; execute failover & remediation immediately.",
        ),
    }
    css_cls, color, headline, description = banner_meta[status]

    st.markdown(
        f"""
        <div class="status-banner {css_cls}">
            <div>
                <div class="status-label" style="color: {color};">{headline}</div>
                <div class="status-desc">{description}</div>
            </div>
            <div style="text-align: right;">
                <div style="font-size: 0.8rem; color: #94A3B8; text-transform: uppercase;">Model Confidence</div>
                <div style="font-size: 1.4rem; font-weight: 800; color: {color};">{confidence:.1f}%</div>
                <div style="font-size: 0.82rem; color: #CBD5E1;">Risk Score: {risk_score:.1f} / 100</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_live_simulator_tab(predictor: DowntimePredictor) -> None:
    """Tab 1: Interactive telemetry simulator with presets and real-time diagnostics."""
    initialize_simulator_state()

    st.subheader("One-Click Incident Scenario Presets")
    preset_cols = st.columns(4)
    for col_widget, preset_name in zip(preset_cols, SCENARIO_PRESETS):
        is_active = st.session_state.get("active_preset") == preset_name
        btn_type = "primary" if is_active else "secondary"
        with col_widget:
            st.button(
                preset_name,
                key=f"preset_btn_{preset_name}",
                on_click=apply_preset,
                args=(preset_name,),
                type=btn_type,
                width="stretch",
            )

    st.markdown("---")
    left_col, right_col = st.columns([1.05, 1.45], gap="large")

    with left_col:
        st.subheader("Live Telemetry Controls")
        telemetry_input: dict[str, float | int] = {}
        slider_col_a, slider_col_b = st.columns(2)
        for idx, feature in enumerate(FEATURE_COLUMNS):
            cfg = SLIDER_CONFIG[feature]
            target_col = slider_col_a if idx % 2 == 0 else slider_col_b
            with target_col:
                telemetry_input[feature] = st.slider(
                    label=cfg["label"],
                    min_value=cfg["min"],
                    max_value=cfg["max"],
                    step=cfg["step"],
                    format=cfg["format"],
                    help=cfg["help"],
                    key=feature,
                )

    prediction = predictor.predict_single(telemetry_input)

    with right_col:
        st.subheader("Real-Time Predictive Assessment")
        render_status_banner(prediction)

        chart_col_1, chart_col_2 = st.columns(2)
        with chart_col_1:
            st.plotly_chart(
                build_risk_gauge(prediction["risk_score"], prediction["predicted_status"]),
                key="live_risk_gauge",
            )
        with chart_col_2:
            st.plotly_chart(
                build_probability_chart(prediction["probabilities"]),
                key="live_probability_bar",
            )

        violated = prediction["violated_thresholds"]
        recommendations = prediction["recommendations"]

        if violated:
            violated_html = "".join(
                f'<span class="badge-violation">{item}</span>' for item in violated
            )
        else:
            violated_html = '<span class="badge-ok">No hard engineering thresholds violated</span>'

        rec_items_html = "".join(f"<li style='margin-bottom: 0.4rem;'>{rec}</li>" for rec in recommendations)

        st.markdown(
            f"""
            <div class="noc-card">
                <h4>Recommended NOC Actions</h4>
                <div style="margin-bottom: 0.85rem;">
                    <div style="font-size: 0.82rem; color: #94A3B8; margin-bottom: 0.35rem; text-transform: uppercase;">
                        Violated Telemetry Parameters ({len(violated)})
                    </div>
                    {violated_html}
                </div>
                <div>
                    <div style="font-size: 0.82rem; color: #94A3B8; margin-bottom: 0.35rem; text-transform: uppercase;">
                        Engineering Remediation Steps
                    </div>
                    <ul style="margin: 0; padding-left: 1.2rem; color: #E2E8F0;">
                        {rec_items_html}
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def validate_uploaded_telemetry(df: pd.DataFrame) -> tuple[bool, str, pd.DataFrame]:
    """Validate uploaded CSV DataFrame for required columns, emptiness, and numeric values."""
    if df.empty:
        return False, "Uploaded CSV contains zero rows.", df

    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        return (
            False,
            f"Missing required telemetry column(s): {', '.join(missing_cols)}. "
            f"Expected all 8 features: {', '.join(FEATURE_COLUMNS)}.",
            df,
        )

    cleaned = df.copy()
    bad_cols: list[str] = []
    for col in FEATURE_COLUMNS:
        coerced = pd.to_numeric(cleaned[col], errors="coerce")
        if coerced.isna().any() or not np.isfinite(coerced.to_numpy(dtype=float)).all():
            bad_cols.append(col)
        cleaned[col] = coerced

    if bad_cols:
        return (
            False,
            f"Non-numeric, missing (NaN), or infinite values detected in column(s): {', '.join(bad_cols)}.",
            df,
        )

    return True, "", cleaned


def style_batch_table(df_display: pd.DataFrame) -> Any:
    """Apply dark NOC status cell styling to batch scan results."""
    def _highlight_status(val: str) -> str:
        if val == "Critical":
            return "background-color: rgba(239, 68, 68, 0.25); color: #FCA5A5; font-weight: 700;"
        if val == "Warning":
            return "background-color: rgba(245, 158, 11, 0.22); color: #FCD34D; font-weight: 700;"
        return "background-color: rgba(16, 185, 129, 0.18); color: #6EE7B7; font-weight: 600;"

    def _highlight_risk(val: float) -> str:
        if val >= 70.0:
            return "color: #FCA5A5; font-weight: 700;"
        if val >= 35.0:
            return "color: #FCD34D; font-weight: 700;"
        return "color: #6EE7B7;"

    return (
        df_display.style
        .map(_highlight_status, subset=["Predicted Status"])
        .map(_highlight_risk, subset=["Risk Score"])
        .format(
            {
                "Risk Score": "{:.1f}",
                "Critical Prob (%)": "{:.1f}%",
                "Warning Prob (%)": "{:.1f}%",
                "Normal Prob (%)": "{:.1f}%",
                "cpu_usage_pct": "{:.1f}",
                "memory_usage_pct": "{:.1f}",
                "server_temp_c": "{:.1f}",
                "bandwidth_util_pct": "{:.1f}",
                "packet_loss_pct": "{:.2f}",
                "network_latency_ms": "{:.1f}",
                "ups_load_pct": "{:.1f}",
            }
        )
    )


def render_batch_scanner_tab(predictor: DowntimePredictor) -> None:
    """Tab 2: Batch CSV log upload, triage table, and downloadable alert report."""
    st.subheader("Batch NOC Telemetry Scanner")
    st.caption(
        "Upload a CSV containing node telemetry logs to score infrastructure health at scale. "
        "Critical and Warning nodes are automatically prioritized at the top of the triage table."
    )

    sample_df = generate_sample_noc_logs()
    sample_csv_bytes = sample_df.to_csv(index=False).encode("utf-8")

    ctrl_col1, ctrl_col2 = st.columns([1.1, 2.2], gap="large")
    with ctrl_col1:
        st.download_button(
            label="Download Sample NOC Logs (CSV)",
            data=sample_csv_bytes,
            file_name="sample_noc_logs.csv",
            mime="text/csv",
            width="stretch",
        )
        st.caption("Generates a 50-node mixed telemetry file (`sample_noc_logs.csv`) ready for upload.")

    with ctrl_col2:
        uploaded_file = st.file_uploader(
            "Upload Telemetry CSV (requires the 8 SentinelNOC features)",
            type=["csv"],
            key="batch_csv_uploader",
        )

    if uploaded_file is None:
        st.info(
            "Upload a telemetry CSV above or click **Download Sample NOC Logs (CSV)** to test batch scanning."
        )
        return

    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not parse the uploaded CSV file: {exc}")
        return

    is_valid, err_msg, validated_df = validate_uploaded_telemetry(raw_df)
    if not is_valid:
        st.error(err_msg)
        return

    predictions = predictor.predict_batch(validated_df)

    report_df = validated_df.copy()
    if "node_id" not in report_df.columns:
        report_df.insert(0, "node_id", [f"NODE-{i:03d}" for i in range(1, len(report_df) + 1)])

    report_df["Predicted Status"] = [p["predicted_status"] for p in predictions]
    report_df["Risk Score"] = [p["risk_score"] for p in predictions]
    report_df["Critical Prob (%)"] = [round(p["probabilities"]["Critical"] * 100.0, 2) for p in predictions]
    report_df["Warning Prob (%)"] = [round(p["probabilities"]["Warning"] * 100.0, 2) for p in predictions]
    report_df["Normal Prob (%)"] = [round(p["probabilities"]["Normal"] * 100.0, 2) for p in predictions]
    report_df["Violated Thresholds"] = [
        " | ".join(p["violated_thresholds"]) if p["violated_thresholds"] else "None"
        for p in predictions
    ]
    report_df["Recommended Actions"] = [" | ".join(p["recommendations"]) for p in predictions]
    report_df["_sort_priority"] = report_df["Predicted Status"].map(STATUS_PRIORITY)

    report_df = (
        report_df.sort_values(by=["_sort_priority", "Risk Score"], ascending=[True, False])
        .drop(columns=["_sort_priority"])
        .reset_index(drop=True)
    )

    total_nodes = len(report_df)
    normal_count = int((report_df["Predicted Status"] == "Normal").sum())
    warning_count = int((report_df["Predicted Status"] == "Warning").sum())
    critical_count = int((report_df["Predicted Status"] == "Critical").sum())

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Total Nodes Scanned", f"{total_nodes}")
    kpi_cols[1].metric("Healthy (Normal)", f"{normal_count}", f"{normal_count / total_nodes * 100:.1f}%")
    kpi_cols[2].metric("Warning Nodes", f"{warning_count}", f"{warning_count / total_nodes * 100:.1f}%")
    kpi_cols[3].metric("Critical Nodes", f"{critical_count}", f"{critical_count / total_nodes * 100:.1f}%")

    display_cols = [
        "node_id",
        "Predicted Status",
        "Risk Score",
        "Critical Prob (%)",
        "Warning Prob (%)",
        "Normal Prob (%)",
        *FEATURE_COLUMNS,
        "Violated Thresholds",
    ]
    st.dataframe(
        style_batch_table(report_df[display_cols]),
        height=440,
        hide_index=True,
    )

    alert_csv_bytes = report_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Alert Report (CSV)",
        data=alert_csv_bytes,
        file_name="sentinel_noc_alert_report.csv",
        mime="text/csv",
        type="primary",
    )


def build_feature_importance_chart(importances: dict[str, float]) -> go.Figure:
    """Create a horizontal Plotly bar chart of normalized feature importances."""
    ordered = sorted(importances.items(), key=lambda item: item[1], reverse=False)
    features = [item[0] for item in ordered]
    scores = [item[1] * 100.0 for item in ordered]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=features,
            orientation="h",
            marker={
                "color": scores,
                "colorscale": [[0.0, "#0E7490"], [0.5, "#10B981"], [1.0, "#34D399"]],
            },
            text=[f"{s:.1f}%" for s in scores],
            textposition="outside",
            textfont={"color": "#F8FAFC"},
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": "Global Feature Importance (%)", "font": {"size": 16, "color": "#CBD5E1"}},
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font={"color": "#F8FAFC"},
        height=390,
        margin={"l": 20, "r": 48, "t": 54, "b": 28},
        xaxis={"range": [0, max(scores) * 1.22], "title": "Relative Importance (%)", "gridcolor": "#1E293B"},
        yaxis={"title": "", "gridcolor": "#1E293B"},
    )
    return fig


def build_confusion_matrix_chart(conf_matrix: list[list[int]]) -> go.Figure:
    """Create an interactive Plotly Confusion Matrix heatmap."""
    labels = ["Normal", "Warning", "Critical"]
    z = np.asarray(conf_matrix, dtype=int)
    row_sums = z.sum(axis=1, keepdims=True)
    pct = np.where(row_sums > 0, (z / row_sums) * 100.0, 0.0)

    text_annotations = [
        [f"{z[r, c]}<br>({pct[r, c]:.1f}%)" for c in range(len(labels))]
        for r in range(len(labels))
    ]

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            text=text_annotations,
            texttemplate="%{text}",
            textfont={"size": 13, "color": "#F8FAFC"},
            colorscale=[[0.0, "#0F172A"], [0.45, "#065F46"], [1.0, "#10B981"]],
            showscale=True,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": "Holdout Test Confusion Matrix", "font": {"size": 16, "color": "#CBD5E1"}},
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font={"color": "#F8FAFC"},
        height=390,
        margin={"l": 24, "r": 24, "t": 54, "b": 36},
        xaxis={"title": "Predicted Class", "side": "bottom"},
        yaxis={"title": "Actual Class", "autorange": "reversed"},
    )
    return fig


def render_analytics_tab(metrics: dict[str, Any]) -> None:
    """Tab 3: Model performance KPIs, algorithm comparison, and explainability plots."""
    st.subheader("Champion Model Performance & Explainability")

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Test Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    kpi_cols[1].metric("Macro F1-Score", f"{metrics['macro_f1'] * 100:.2f}%")
    kpi_cols[2].metric("Critical-Class Recall", f"{metrics['critical_recall'] * 100:.2f}%")
    kpi_cols[3].metric("Champion Model", metrics["winning_model"], f"{metrics['model_size_mb']:.2f} MB")

    st.markdown("#### 5-Fold Stratified CV & Holdout Test Comparison")
    comp_df = pd.DataFrame(metrics["model_comparison"]).rename(
        columns={
            "model": "Algorithm",
            "cv_accuracy": "CV Accuracy",
            "cv_macro_f1": "CV Macro F1",
            "cv_critical_recall": "CV Critical Recall",
            "cv_selection_score": "CV Composite Score",
            "test_accuracy": "Test Accuracy",
            "test_macro_f1": "Test Macro F1",
            "test_critical_recall": "Test Critical Recall",
        }
    )
    st.dataframe(
        comp_df.style.format(
            {
                "CV Accuracy": "{:.4f}",
                "CV Macro F1": "{:.4f}",
                "CV Critical Recall": "{:.4f}",
                "CV Composite Score": "{:.4f}",
                "Test Accuracy": "{:.4f}",
                "Test Macro F1": "{:.4f}",
                "Test Critical Recall": "{:.4f}",
            }
        ),
        hide_index=True,
    )

    viz_col1, viz_col2 = st.columns(2, gap="large")
    with viz_col1:
        st.plotly_chart(
            build_feature_importance_chart(metrics["feature_importances"]),
            key="analytics_feature_importance",
        )
    with viz_col2:
        st.plotly_chart(
            build_confusion_matrix_chart(metrics["confusion_matrix"]),
            key="analytics_confusion_matrix",
        )


def main() -> None:
    inject_noc_styles()

    try:
        predictor = load_predictor()
        metrics = load_metrics()
    except FileNotFoundError as exc:
        st.error(
            f"Required model artifact missing: {exc}. "
            "Run `python data/generate_dataset.py` and `python src/train_model.py` first."
        )
        return

    st.markdown(
        f"""
        <div class="noc-header">
            <div>
                <div class="noc-title">Sentinel<span>NOC</span></div>
                <div class="noc-subtitle">
                    Predictive Data Center &amp; Network Downtime Monitor — Smart City Surveillance &amp; ICCC Operations
                </div>
            </div>
            <div class="noc-pill">
                Active Model: {metrics["winning_model"]} &nbsp;|&nbsp; Critical Recall: {metrics["critical_recall"] * 100:.1f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Live NOC Telemetry Simulator",
            "Batch Log Scanner (CSV Upload)",
            "Model Analytics & Explainability",
        ]
    )

    with tab1:
        render_live_simulator_tab(predictor)

    with tab2:
        render_batch_scanner_tab(predictor)

    with tab3:
        render_analytics_tab(metrics)


if __name__ == "__main__":
    main()
