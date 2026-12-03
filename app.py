"""NetPulse AI — Predictive Infrastructure & Smart City NOC Intelligence."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.gemini_service import NetPulseGeminiAssistant
from src.predictor import DowntimePredictor, FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parent
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
STYLES_PATH = PROJECT_ROOT / "assets" / "styles.css"
CUSTOM_PRESET_LABEL = "Custom Manual Override"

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

SLIDER_GROUPS: list[tuple[str, list[str]]] = [
    ("Compute & Thermal", ["cpu_usage_pct", "memory_usage_pct", "server_temp_c"]),
    ("Network & Fiber", ["bandwidth_util_pct", "packet_loss_pct", "network_latency_ms"]),
    ("Surveillance & Power", ["active_camera_streams", "ups_load_pct"]),
]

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
        "cpu_usage_pct": 42.0,
        "memory_usage_pct": 52.0,
        "server_temp_c": 46.0,
        "bandwidth_util_pct": 94.5,
        "packet_loss_pct": 10.50,
        "network_latency_ms": 265.0,
        "active_camera_streams": 1820,
        "ups_load_pct": 54.0,
    },
    "Peak Event Surge (2,000+ Cameras)": {
        "cpu_usage_pct": 94.5,
        "memory_usage_pct": 92.0,
        "server_temp_c": 82.5,
        "bandwidth_util_pct": 94.0,
        "packet_loss_pct": 6.40,
        "network_latency_ms": 205.0,
        "active_camera_streams": 2360,
        "ups_load_pct": 91.0,
    },
}


st.set_page_config(
    page_title="NetPulse AI | Predictive Infrastructure Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_html(html: str) -> None:
    """Render HTML safely via st.markdown without CommonMark blank-line or 4-space code-block bugs."""
    compact = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def load_styles() -> None:
    """Inject external enterprise CSS design system and ambient background orbs."""
    if STYLES_PATH.exists():
        raw_css = STYLES_PATH.read_text(encoding="utf-8")
        compact_css = " ".join(line.strip() for line in raw_css.splitlines() if line.strip())
        st.markdown(f"<style>{compact_css}</style>", unsafe_allow_html=True)
    render_html(
        """
        <div class="np-ambient-orbs">
            <div class="np-orb np-orb-cyan"></div>
            <div class="np-orb np-orb-emerald"></div>
        </div>
        """
    )


def get_logo_svg(size: int = 44, uid: str = "hdr") -> str:
    """Return custom animated NetPulse AI geometric shield + ECG pulse SVG."""
    grad_id = f"npGrad_{uid}"
    return "\n".join(
        line.strip()
        for line in f"""
        <svg width="{size}" height="{size}" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="NetPulse AI Logo">
          <defs>
            <linearGradient id="{grad_id}" x1="6" y1="6" x2="58" y2="58" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stop-color="#06B6D4"/>
              <stop offset="100%" stop-color="#10B981"/>
            </linearGradient>
          </defs>
          <path d="M32 5L54 14V31C54 45.2 44.6 55.6 32 59C19.4 55.6 10 45.2 10 31V14L32 5Z"
                fill="rgba(6, 182, 212, 0.10)" stroke="url(#{grad_id})" stroke-width="2.4"/>
          <circle cx="32" cy="32" r="16" stroke="rgba(148, 163, 184, 0.25)" stroke-width="1.2" stroke-dasharray="3 3"/>
          <path class="ecg-path" d="M14 33H22L26 22L31 43L36 27L39 33H50"
                stroke="url(#{grad_id})" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
          <circle cx="50" cy="33" r="2.6" fill="#10B981"/>
        </svg>
        """.splitlines()
        if line.strip()
    )


def get_topology_svg() -> str:
    """Return animated SVG live Smart City -> ICCC -> NetPulse AI network topology."""
    return "\n".join(
        line.strip()
        for line in """
        <div class="np-glass-card" style="padding: 1.15rem 1.25rem; height: 100%;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.55rem;">
                <span class="np-mono" style="font-size:0.76rem; color:#67E8F9; font-weight:700; letter-spacing:0.06em;">
                    LIVE TOPOLOGY TELEMETRY STREAM
                </span>
                <span class="np-mono" style="font-size:0.74rem; color:#6EE7B7;">
                    <span class="live-dot" style="margin-right:6px;"></span>SYNCED
                </span>
            </div>
            <svg viewBox="0 0 600 285" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Live Network Topology">
              <defs>
                <linearGradient id="linkGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                  <stop offset="0%" stop-color="#06B6D4" stop-opacity="0.85"/>
                  <stop offset="100%" stop-color="#10B981" stop-opacity="0.85"/>
                </linearGradient>
                <filter id="glowDot" x="-50%" y="-50%" width="200%" height="200%">
                  <feGaussianBlur stdDeviation="2.5" result="blur"/>
                  <feMerge>
                    <feMergeNode in="blur"/>
                    <feMergeNode in="SourceGraphic"/>
                  </feMerge>
                </filter>
              </defs>
              <rect x="6" y="6" width="588" height="273" rx="14" fill="rgba(4, 8, 20, 0.55)" stroke="rgba(148,163,184,0.16)"/>
              <path id="p1" d="M128 78 C185 78, 195 142, 245 142" stroke="url(#linkGrad)" stroke-width="2" fill="none" stroke-dasharray="5 5"/>
              <path id="p2" d="M128 206 C185 206, 195 142, 245 142" stroke="url(#linkGrad)" stroke-width="2" fill="none" stroke-dasharray="5 5"/>
              <path id="p3" d="M345 142 L435 142" stroke="url(#linkGrad)" stroke-width="2.4" fill="none"/>
              <path id="p4" d="M495 102 L495 62 L300 62 L300 102" stroke="rgba(6, 182, 212, 0.42)" stroke-width="1.5" fill="none" stroke-dasharray="4 4"/>
              <circle r="4.2" fill="#22D3EE" filter="url(#glowDot)">
                <animateMotion dur="2.1s" repeatCount="indefinite"><mpath href="#p1"/></animateMotion>
              </circle>
              <circle r="4.2" fill="#10B981" filter="url(#glowDot)">
                <animateMotion dur="2.5s" repeatCount="indefinite" begin="0.6s"><mpath href="#p2"/></animateMotion>
              </circle>
              <circle r="4.8" fill="#6EE7B7" filter="url(#glowDot)">
                <animateMotion dur="1.5s" repeatCount="indefinite"><mpath href="#p3"/></animateMotion>
              </circle>
              <circle r="3.4" fill="#67E8F9" filter="url(#glowDot)">
                <animateMotion dur="3.2s" repeatCount="indefinite"><mpath href="#p4"/></animateMotion>
              </circle>
              <rect x="24" y="46" width="108" height="64" rx="12" fill="rgba(15,23,42,0.92)" stroke="rgba(6,182,212,0.55)" stroke-width="1.5"/>
              <text x="78" y="72" text-anchor="middle" fill="#F8FAFC" font-size="11.5" font-weight="700" font-family="Inter, sans-serif">Edge CCTV</text>
              <text x="78" y="90" text-anchor="middle" fill="#67E8F9" font-size="9.5" font-family="JetBrains Mono, monospace">2,400+ RTSP</text>
              <rect x="24" y="174" width="108" height="64" rx="12" fill="rgba(15,23,42,0.92)" stroke="rgba(16,185,129,0.55)" stroke-width="1.5"/>
              <text x="78" y="200" text-anchor="middle" fill="#F8FAFC" font-size="11.5" font-weight="700" font-family="Inter, sans-serif">Core Fiber</text>
              <text x="78" y="218" text-anchor="middle" fill="#6EE7B7" font-size="9.5" font-family="JetBrains Mono, monospace">HSRP / LACP</text>
              <rect x="242" y="102" width="110" height="80" rx="14" fill="rgba(15,23,42,0.95)" stroke="rgba(6,182,212,0.7)" stroke-width="1.8"/>
              <text x="297" y="134" text-anchor="middle" fill="#F8FAFC" font-size="12" font-weight="700" font-family="Inter, sans-serif">ICCC Data</text>
              <text x="297" y="150" text-anchor="middle" fill="#F8FAFC" font-size="12" font-weight="700" font-family="Inter, sans-serif">Center VMS</text>
              <text x="297" y="168" text-anchor="middle" fill="#94A3B8" font-size="9" font-family="JetBrains Mono, monospace">CRAC · UPS · CPU</text>
              <rect x="434" y="98" width="138" height="88" rx="14" fill="rgba(6,78,59,0.34)" stroke="#10B981" stroke-width="2"/>
              <text x="503" y="129" text-anchor="middle" fill="#FFFFFF" font-size="12.5" font-weight="800" font-family="Plus Jakarta Sans, sans-serif">NetPulse AI</text>
              <text x="503" y="147" text-anchor="middle" fill="#6EE7B7" font-size="10" font-family="JetBrains Mono, monospace">ML + Guardrail</text>
              <text x="503" y="166" text-anchor="middle" fill="#CBD5E1" font-size="9.2" font-family="JetBrains Mono, monospace">&lt; 15ms Score</text>
              <text x="398" y="52" text-anchor="middle" fill="#67E8F9" font-size="9" font-family="JetBrains Mono, monospace">AUTOMATED NOC PLAYBOOK</text>
            </svg>
        </div>
        """.splitlines()
        if line.strip()
    )


@st.cache_resource
def load_predictor() -> DowntimePredictor:
    """Load the serialized NetPulse AI model pipeline once per server session."""
    return DowntimePredictor()


@st.cache_resource
def load_gemini_assistant() -> NetPulseGeminiAssistant:
    """Initialize the NetPulse Gemini AI service once per server session."""
    return NetPulseGeminiAssistant()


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
                    "packet_loss_pct": rng.uniform(5.2, 13.5),
                    "network_latency_ms": rng.uniform(185, 330),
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


def sync_preset_state_with_sliders() -> None:
    """Switch active_preset to Custom Manual Override if any slider diverged from preset values."""
    active = st.session_state.get("active_preset", CUSTOM_PRESET_LABEL)
    if active in SCENARIO_PRESETS:
        preset_values = SCENARIO_PRESETS[active]
        diverged = any(
            abs(float(st.session_state[col]) - float(target)) > 1e-6
            for col, target in preset_values.items()
        )
        if diverged:
            st.session_state["active_preset"] = CUSTOM_PRESET_LABEL


def apply_preset(preset_name: str) -> None:
    """Callback updating all telemetry slider keys safely prior to rerun."""
    st.session_state["active_preset"] = preset_name
    for col, val in SCENARIO_PRESETS[preset_name].items():
        st.session_state[col] = val


def render_top_header(metrics: dict[str, Any], gemini_assistant: NetPulseGeminiAssistant) -> None:
    """Render sticky top glassmorphic enterprise header bar."""
    accuracy_pct = metrics["accuracy"] * 100.0
    if gemini_assistant.is_configured:
        status_pill_html = '<div class="np-pill np-pill-live"><span class="live-dot"></span>ML + GEMINI AI LIVE</div>'
    else:
        status_pill_html = '<div class="np-pill np-pill-warn"><span class="amber-dot"></span>ML ACTIVE (AI KEY NEEDED)</div>'

    render_html(
        f"""
        <div class="np-topbar">
            <div class="np-brand">
                {get_logo_svg(46, uid="hdr")}
                <div>
                    <div class="np-wordmark">NetPulse <span>AI</span></div>
                    <div class="np-tagline">Predictive Data Center &amp; Smart City NOC Intelligence</div>
                </div>
            </div>
            <div class="np-header-pills">
                {status_pill_html}
                <div class="np-pill np-pill-acc">ACCURACY: {accuracy_pct:.1f}%</div>
                <div class="np-pill np-pill-cluster">CLUSTER: ICCC-CORE-01</div>
            </div>
        </div>
        """
    )


def render_command_home_tab(metrics: dict[str, Any]) -> None:
    """Tab 1: Executive Command Home screen with hero, KPIs, node matrix, and flow strip."""
    hero_col1, hero_col2 = st.columns([1.1, 1.05], gap="large")
    with hero_col1:
        render_html(
            """
            <div class="np-hero-card">
                <div class="np-hero-kicker">
                    <span class="live-dot"></span> AI ENGINE ONLINE • HYBRID NOC GUARDRAILS
                </div>
                <h1 class="np-hero-title">
                    Predict Outages Before <span>Infrastructure Goes Dark</span>
                </h1>
                <p class="np-hero-copy">
                    Real-time downtime intelligence purpose-built for Data Center NOCs, Core Fiber Rings, and
                    Smart City Surveillance (ICCC) operations. Detect single-domain faults and compound cascades
                    before camera feeds or mission-critical racks drop offline.
                </p>
                <div class="np-feature-badges">
                    <span class="np-feature-badge">8 Real-Time Telemetry Vectors</span>
                    <span class="np-feature-badge">Hybrid ML + NOC Guardrails</span>
                    <span class="np-feature-badge">&lt; 15ms Inference</span>
                </div>
            </div>
            """
        )
    with hero_col2:
        render_html(get_topology_svg())

    render_html("<div style='height: 1rem;'></div>")

    # 4 Glassmorphic Live KPI Cards
    kpi_cols = st.columns(4, gap="medium")
    kpis = [
        (
            "Champion Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%",
            f"{metrics['winning_model']} ({metrics['model_size_mb']:.2f} MB)",
        ),
        (
            "Critical-Class Recall",
            f"{metrics['critical_recall'] * 100:.2f}%",
            "Zero Critical Missed as Normal",
        ),
        (
            "Macro F1-Score",
            f"{metrics['macro_f1'] * 100:.2f}%",
            "5-Fold Stratified Cross-Validation",
        ),
        (
            "Active Guardrails",
            "8 Vectors",
            "6 Hard Safety Escalation Rules",
        ),
    ]
    for col_widget, (label, value, sub) in zip(kpi_cols, kpis):
        with col_widget:
            render_html(
                f"""
                <div class="np-kpi-card">
                    <div class="np-kpi-label">{label}</div>
                    <div class="np-kpi-value">{value}</div>
                    <div class="np-kpi-sub">{sub}</div>
                </div>
                """
            )

    st.markdown("<div style='height: 1.15rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### Live Cluster Node Health Matrix")

    nodes = [
        ("CORE-FIBER-RING-01", "HEALTHY", "96%", "11.4 ms", "live-dot", "np-progress-fill-green", "HSRP / LACP Optical Ring"),
        ("DC-RACK-A4 • VMS", "HEALTHY", "92%", "14.2 ms", "live-dot", "np-progress-fill-green", "Video Analytics & NVR Pool"),
        ("SMART-CAM-ZONE-01", "ELEVATED", "74%", "42.8 ms", "amber-dot", "np-progress-fill-amber", "1,740 Active RTSP Feeds"),
        ("CRAC-COOLING-02", "HEALTHY", "94%", "9.6 ms", "live-dot", "np-progress-fill-green", "Cold-Aisle Chiller Loop"),
    ]
    node_cols = st.columns(4, gap="medium")
    for col_widget, (name, state, health_pct, latency, dot_cls, fill_cls, role) in zip(node_cols, nodes):
        state_color = "#6EE7B7" if state == "HEALTHY" else "#FCD34D"
        with col_widget:
            render_html(
                f"""
                <div class="np-node-card">
                    <div class="np-node-header">
                        <span class="np-node-name">{name}</span>
                        <span class="np-latency-badge">{latency}</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; align-items:center; font-size:0.78rem; color:#94A3B8;">
                        <span><span class="{dot_cls}" style="margin-right:6px;"></span><strong style="color:{state_color};">{state}</strong></span>
                        <span class="np-mono" style="color:#E2E8F0;">Health {health_pct}</span>
                    </div>
                    <div class="np-progress-track">
                        <div class="{fill_cls}" style="width: {health_pct};"></div>
                    </div>
                    <div style="font-size:0.78rem; color:#94A3B8;">{role}</div>
                </div>
                """
            )

    st.markdown("<div style='height: 1.15rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### End-to-End Predictive Architecture Flow")
    steps = [
        ("01. Telemetry Ingestion", "Streams 8 compute, thermal, optical fiber, RTSP camera & UPS metrics per node."),
        ("02. Ensemble ML Scoring", "StandardScaler + RandomForest pipeline computes class probabilities in <15ms."),
        ("03. NOC Safety Guardrails", "Deterministic safety layer guarantees hard Critical/Warning SLA escalation."),
        ("04. Automated Remediation", "Surfaces violated thresholds and step-by-step NOC engineering playbooks."),
    ]
    step_cols = st.columns(4, gap="medium")
    for col_widget, (title, desc) in zip(step_cols, steps):
        with col_widget:
            num, heading = title.split(". ", 1)
            render_html(
                f"""
                <div class="np-step-card">
                    <div class="np-step-num">STEP {num}</div>
                    <div class="np-step-title">{heading}</div>
                    <div class="np-step-desc">{desc}</div>
                </div>
                """
            )


def build_risk_gauge(risk_score: float, status: str) -> go.Figure:
    """Create a transparent Plotly Risk Score gauge (0-100) with zero text overlap."""
    accent = STATUS_COLORS[status]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score,
            domain={"x": [0.08, 0.92], "y": [0.08, 0.84]},
            number={
                "suffix": " / 100",
                "valueformat": ".1f",
                "font": {"size": 25, "family": "JetBrains Mono, monospace", "color": "#F8FAFC"},
            },
            title={"text": "Composite Risk Score", "font": {"size": 14, "color": "#CBD5E1"}},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickmode": "array",
                    "tickvals": [0, 25, 50, 75, 100],
                    "tickwidth": 1,
                    "tickcolor": "#64748B",
                    "tickfont": {"size": 11, "color": "#94A3B8"},
                },
                "bar": {"color": accent, "thickness": 0.28},
                "bgcolor": "rgba(15, 23, 42, 0.75)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.25)",
                "steps": [
                    {"range": [0, 35], "color": "rgba(16, 185, 129, 0.16)"},
                    {"range": [35, 70], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [70, 100], "color": "rgba(239, 68, 68, 0.20)"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#F8FAFC"},
        height=310,
        margin={"l": 30, "r": 30, "t": 54, "b": 28},
    )
    return fig


def build_probability_chart(probabilities: dict[str, float]) -> go.Figure:
    """Create a transparent horizontal Plotly bar chart of class probabilities without clipping."""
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
            cliponaxis=False,
            textfont={"color": "#E2E8F0", "size": 12, "family": "JetBrains Mono, monospace"},
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": "ML Class Probability Distribution", "font": {"size": 14, "color": "#E2E8F0"}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E2E8F0"},
        height=310,
        margin={"l": 20, "r": 46, "t": 54, "b": 42},
        xaxis={
            "range": [0, 122],
            "title": "Probability (%)",
            "automargin": True,
            "gridcolor": "rgba(148, 163, 184, 0.12)",
            "zerolinecolor": "rgba(148, 163, 184, 0.25)",
            "tickfont": {"color": "#94A3B8"},
        },
        yaxis={
            "title": "",
            "automargin": True,
            "gridcolor": "rgba(148, 163, 184, 0.10)",
            "tickfont": {"color": "#E2E8F0"},
        },
    )
    return fig


def render_status_banner(prediction: dict[str, Any]) -> None:
    """Render the colour-coded NOC prediction banner aligned with Risk Score and Guardrail."""
    status = prediction["predicted_status"]
    risk_score = prediction["risk_score"]
    confidence = prediction["probabilities"][status] * 100.0
    decision_source = prediction["decision_source"]
    ml_status = prediction["ml_predicted_status"]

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
            "Telemetry shows elevated stress or threshold warning; schedule preventive NOC mitigation.",
        ),
        "Critical": (
            "status-critical",
            "#EF4444",
            "CRITICAL FAILURE RISK — IMMEDIATE ACTION REQUIRED",
            "Severe outage conditions detected across ICCC infrastructure; execute failover & remediation immediately.",
        ),
    }
    css_cls, color, headline, description = banner_meta[status]

    source_display = "ML Model" if decision_source == "ML Predictive Engine" else "Hybrid ML + NOC Guardrail"
    if decision_source == "Hybrid ML + NOC Safety Guardrail" and ml_status != status:
        source_display = f"Hybrid ML + NOC Guardrail (Escalated from ML: {ml_status})"

    render_html(
        f"""
        <div class="status-banner {css_cls}">
            <div style="flex: 1 1 320px;">
                <div class="status-label" style="color: {color};">{headline}</div>
                <div class="status-desc">{description}</div>
                <span class="decision-tag">Decision Source: {source_display}</span>
            </div>
            <div style="text-align: right;">
                <div style="font-size: 0.76rem; color: #94A3B8; text-transform: uppercase;">Risk Score</div>
                <div class="np-mono" style="font-size: 1.55rem; font-weight: 800; color: {color};">{risk_score:.1f} / 100</div>
                <div class="np-mono" style="font-size: 0.8rem; color: #CBD5E1;">Confidence ({status}): {confidence:.1f}%</div>
            </div>
        </div>
        """
    )


def _compute_report_cache_key(
    telemetry: dict[str, Any],
    prediction: dict[str, Any],
    manager_name: str,
    cluster_id: str,
) -> str:
    """Build deterministic session cache key for generated Gemini incident reports."""
    payload = {
        "telemetry": {k: float(telemetry[k]) for k in FEATURE_COLUMNS},
        "status": prediction["predicted_status"],
        "risk_score": prediction["risk_score"],
        "manager": manager_name.strip(),
        "cluster": cluster_id.strip(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def render_incident_report_section(
    telemetry_input: dict[str, Any],
    prediction: dict[str, Any],
    gemini_assistant: NetPulseGeminiAssistant,
) -> None:
    """Feature 1: On-demand Gemini Executive Incident Report & Manager Email inside Tab 2."""
    status = prediction["predicted_status"]
    btn_accent = {
        "Critical": ("rgba(239, 68, 68, 0.24)", "rgba(239, 68, 68, 0.72)", "#FECACA"),
        "Warning": ("rgba(245, 158, 11, 0.22)", "rgba(245, 158, 11, 0.70)", "#FDE68A"),
        "Normal": ("rgba(6, 182, 212, 0.20)", "rgba(6, 182, 212, 0.65)", "#CFFAFE"),
    }[status]
    st.markdown(
        f"<style>.st-key-generate_incident_report_btn button{{background:{btn_accent[0]} !important;border:1px solid {btn_accent[1]} !important;color:{btn_accent[2]} !important;font-weight:700 !important;}}</style>",
        unsafe_allow_html=True,
    )

    render_html('<div class="np-incident-section"></div>')
    with st.container(border=True):
        st.markdown("#### ⚡ Executive Incident Report & Manager Email")
        ctrl_col1, ctrl_col2 = st.columns(2, gap="medium")
        with ctrl_col1:
            manager_name = st.text_input(
                "Recipient / Manager Name",
                value="NOC Operations Manager",
                key="report_manager_name",
            )
        with ctrl_col2:
            cluster_id = st.text_input(
                "Cluster / Site ID",
                value="ICCC-CORE-01",
                key="report_cluster_id",
            )

        generate_clicked = st.button(
            "📋 Generate Incident Report & Manager Email",
            key="generate_incident_report_btn",
            width="stretch",
        )

        if "incident_reports_cache" not in st.session_state:
            st.session_state["incident_reports_cache"] = {}

        cache_key = _compute_report_cache_key(telemetry_input, prediction, manager_name, cluster_id)
        if generate_clicked:
            with st.spinner("Generating executive report & escalation email with Gemini AI..."):
                report_result = gemini_assistant.generate_incident_report_and_email(
                    telemetry=telemetry_input,
                    prediction=prediction,
                    manager_name=manager_name,
                    cluster_id=cluster_id,
                )
            st.session_state["incident_reports_cache"][cache_key] = report_result

        cached_report = st.session_state["incident_reports_cache"].get(cache_key)
        if not cached_report:
            st.caption("Click above to generate a live AI executive incident brief and ready-to-send manager escalation email.")
            return

        if not cached_report.get("ok"):
            safe_err = html.escape(str(cached_report.get("error", "Gemini AI unavailable.")))
            render_html(f'<div class="np-amber-notice">{safe_err}</div>')
            return

        inc_id = html.escape(str(cached_report["incident_id"]))
        severity = html.escape(str(cached_report["severity"]))
        generated_at = html.escape(str(cached_report["generated_at"]))
        sev_cls = "np-sev-p1" if "P1" in severity else ("np-sev-p2" if "P2" in severity else "np-sev-p3")

        render_html(
            f"""
            <div class="np-incident-header">
                <div style="display:flex; align-items:center; gap:0.55rem; flex-wrap:wrap;">
                    <span class="np-inc-id">{inc_id}</span>
                    <span class="{sev_cls}">{severity}</span>
                </div>
                <span class="np-mono" style="font-size:0.78rem; color:#94A3B8;">Generated: {generated_at}</span>
            </div>
            """
        )

        subtab_report, subtab_email = st.tabs(["📄 Formal Incident Report", "✉️ Ready-to-Send Manager Email"])
        with subtab_report:
            with st.container(border=True):
                st.markdown(cached_report["report_markdown"])
            st.download_button(
                label="⬇️ Download Full Report (.md)",
                data=cached_report["report_markdown"].encode("utf-8"),
                file_name=f"{cached_report['incident_id']}_incident_report.md",
                mime="text/markdown",
                key=f"dl_report_{cache_key[:10]}",
                width="stretch",
            )

        with subtab_email:
            raw_subject = cached_report["email_subject"]
            raw_body = cached_report["email_body"]
            safe_subject = html.escape(raw_subject)
            safe_body_html = html.escape(raw_body).replace("\n", "<br>")
            mailto_href = f"mailto:?subject={quote(raw_subject)}&body={quote(raw_body)}"

            render_html(
                f"""
                <div class="np-email-preview">
                    <div class="np-subject-pill">Subject: {safe_subject}</div>
                    <div style="color:#E2E8F0; font-size:0.9rem; line-height:1.6;">{safe_body_html}</div>
                </div>
                """
            )
            st.code(f"Subject: {raw_subject}\n\n{raw_body}", language=None)
            render_html(
                f'<a class="np-mailto-btn" href="{mailto_href}" target="_blank" rel="noopener noreferrer">📧 Open in Email Client</a>'
            )


def render_live_simulator_tab(
    predictor: DowntimePredictor,
    gemini_assistant: NetPulseGeminiAssistant,
) -> tuple[dict[str, float | int], dict[str, Any]]:
    """Tab 2: Interactive telemetry simulator with presets, grouped sliders, and diagnostics."""
    initialize_simulator_state()
    sync_preset_state_with_sliders()

    active_preset = st.session_state.get("active_preset", CUSTOM_PRESET_LABEL)
    tag_class = "scenario-custom-tag" if active_preset == CUSTOM_PRESET_LABEL else "scenario-active-tag"

    render_html(
        f"""
        <div class="scenario-pill-row">
            <h3 style="margin: 0; font-size: 1.15rem; color: #F8FAFC;">Scenario Presets &amp; Telemetry Injection</h3>
            <span class="{tag_class}">Active Mode: {active_preset}</span>
        </div>
        """
    )

    preset_cols = st.columns(4)
    for col_widget, preset_name in zip(preset_cols, SCENARIO_PRESETS):
        is_active = active_preset == preset_name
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

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
    left_col, right_col = st.columns([1.0, 1.45], gap="large")

    with left_col:
        telemetry_input: dict[str, float | int] = {}
        for group_title, features in SLIDER_GROUPS:
            with st.container(border=True):
                st.markdown(f'<div class="np-group-header">{group_title}</div>', unsafe_allow_html=True)
                for feature in features:
                    cfg = SLIDER_CONFIG[feature]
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
        render_status_banner(prediction)

        chart_col_1, chart_col_2 = st.columns(2, gap="medium")
        with chart_col_1:
            with st.container(border=True):
                st.plotly_chart(
                    build_risk_gauge(prediction["risk_score"], prediction["predicted_status"]),
                    key="live_risk_gauge",
                )
        with chart_col_2:
            with st.container(border=True):
                st.plotly_chart(
                    build_probability_chart(prediction["probabilities"]),
                    key="live_probability_bar",
                )

        violated = prediction["violated_thresholds"]
        crit_violations = prediction["critical_violations"]
        warn_violations = prediction["warning_violations"]
        recommendations = prediction["recommendations"]

        if violated:
            badges = [f'<span class="badge-violation-crit">{item}</span>' for item in crit_violations]
            badges.extend(f'<span class="badge-violation-warn">{item}</span>' for item in warn_violations)
            violated_html = "".join(badges)
        else:
            violated_html = '<span class="badge-ok">No hard engineering thresholds violated</span>'

        rec_items_html = "".join(
            f"<li style='margin-bottom: 0.45rem; line-height: 1.5;'>{rec}</li>"
            for rec in recommendations
        )

        render_html(
            f"""
            <div class="noc-card">
                <h4>NOC Remediation Playbook</h4>
                <div style="margin-bottom: 0.9rem;">
                    <div style="font-size: 0.78rem; color: #94A3B8; margin-bottom: 0.4rem; text-transform: uppercase; letter-spacing: 0.05em;">
                        Violated Telemetry Parameters ({len(violated)})
                    </div>
                    {violated_html}
                </div>
                <div>
                    <div style="font-size: 0.78rem; color: #94A3B8; margin-bottom: 0.4rem; text-transform: uppercase; letter-spacing: 0.05em;">
                        Engineering Action Steps
                    </div>
                    <ol style="margin: 0; padding-left: 1.25rem; color: #E2E8F0;">
                        {rec_items_html}
                    </ol>
                </div>
            </div>
            <div class="np-ai-tip">
                💬 Need a simple Marathi/English explanation? Open the <strong>🤖 AI NOC Assistant</strong> tab — live numbers are synced automatically.
            </div>
            """
        )

        render_incident_report_section(telemetry_input, prediction, gemini_assistant)

    return telemetry_input, prediction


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


def build_fleet_donut_chart(normal_cnt: int, warning_cnt: int, critical_cnt: int) -> go.Figure:
    """Create a transparent dark-mode Plotly Donut chart for scanned fleet health."""
    labels = ["Normal", "Warning", "Critical"]
    values = [normal_cnt, warning_cnt, critical_cnt]
    colors = [STATUS_COLORS["Normal"], STATUS_COLORS["Warning"], STATUS_COLORS["Critical"]]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.62,
            marker={"colors": colors, "line": {"color": "#040814", "width": 2}},
            textinfo="label+percent",
            textfont={"color": "#F8FAFC", "size": 12},
            hovertemplate="%{label}: %{value} nodes (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": "Fleet Health Distribution", "font": {"size": 14, "color": "#E2E8F0"}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E2E8F0"},
        height=290,
        margin={"l": 16, "r": 16, "t": 48, "b": 16},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.08, "xanchor": "center", "x": 0.5},
    )
    return fig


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
    """Tab 3: Batch CSV log upload, donut summary, severity filter, and downloadable report."""
    st.subheader("Batch NOC Telemetry Scanner")
    st.caption(
        "Upload a CSV containing node telemetry logs to score infrastructure health at scale. "
        "Critical and Warning nodes are automatically prioritized at the top of the triage table."
    )

    sample_df = generate_sample_noc_logs()
    sample_csv_bytes = sample_df.to_csv(index=False).encode("utf-8")

    with st.container(border=True):
        ctrl_col1, ctrl_col2 = st.columns([1.15, 2.15], gap="large")
        with ctrl_col1:
            st.download_button(
                label="Download Sample NOC Logs (50 Nodes)",
                data=sample_csv_bytes,
                file_name="netpulse_ai_sample_logs.csv",
                mime="text/csv",
                width="stretch",
            )
            st.caption("Generates `netpulse_ai_sample_logs.csv` with a 50-node Normal/Warning/Critical mix.")

        with ctrl_col2:
            uploaded_file = st.file_uploader(
                "Upload Telemetry CSV (requires the 8 NetPulse AI features)",
                type=["csv"],
                key="batch_csv_uploader",
            )

    if uploaded_file is None:
        st.info(
            "Upload a telemetry CSV above or click **Download Sample NOC Logs (50 Nodes)** to test batch scanning."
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
        report_df.insert(0, "node_id", [f"ICCC-NODE-{i:03d}" for i in range(1, len(report_df) + 1)])

    report_df["Predicted Status"] = [p["predicted_status"] for p in predictions]
    report_df["Risk Score"] = [p["risk_score"] for p in predictions]
    report_df["Decision Source"] = [p["decision_source"] for p in predictions]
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

    top_left, top_right = st.columns([1.45, 1.0], gap="large")
    with top_left:
        kpi_row1 = st.columns(2)
        kpi_row1[0].metric("Total Nodes Scanned", f"{total_nodes}")
        kpi_row1[1].metric("Healthy (Normal)", f"{normal_count}", f"{normal_count / total_nodes * 100:.1f}%")
        kpi_row2 = st.columns(2)
        kpi_row2[0].metric("Warning Nodes", f"{warning_count}", f"{warning_count / total_nodes * 100:.1f}%")
        kpi_row2[1].metric("Critical Nodes", f"{critical_count}", f"{critical_count / total_nodes * 100:.1f}%")

    with top_right:
        with st.container(border=True):
            st.plotly_chart(
                build_fleet_donut_chart(normal_count, warning_count, critical_count),
                key="batch_fleet_donut",
            )

    st.markdown("#### Filter & Inspect Scanned Nodes")
    severity_filter = st.pills(
        "Filter by Severity",
        options=["All", "Critical", "Warning", "Normal"],
        default="All",
        selection_mode="single",
        label_visibility="collapsed",
        key="batch_severity_filter",
    )

    filtered_df = report_df if (not severity_filter or severity_filter == "All") else report_df[report_df["Predicted Status"] == severity_filter]

    display_cols = [
        "node_id",
        "Predicted Status",
        "Risk Score",
        "Decision Source",
        "Critical Prob (%)",
        "Warning Prob (%)",
        "Normal Prob (%)",
        *FEATURE_COLUMNS,
        "Violated Thresholds",
    ]
    st.dataframe(
        style_batch_table(filtered_df[display_cols]),
        height=420,
        hide_index=True,
    )

    alert_csv_bytes = report_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download NetPulse AI Alert Report (CSV)",
        data=alert_csv_bytes,
        file_name="netpulse_ai_alert_report.csv",
        mime="text/csv",
        type="primary",
    )


def build_feature_importance_chart(importances: dict[str, float]) -> go.Figure:
    """Create a transparent horizontal Plotly bar chart of feature importances with safe margins."""
    ordered = sorted(importances.items(), key=lambda item: item[1], reverse=False)
    features = [item[0] for item in ordered]
    scores = [item[1] * 100.0 for item in ordered]
    max_score = max(scores) if scores else 10.0

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=features,
            orientation="h",
            marker={
                "color": scores,
                "colorscale": [[0.0, "#0E7490"], [0.5, "#06B6D4"], [1.0, "#10B981"]],
            },
            text=[f"{s:.1f}%" for s in scores],
            textposition="outside",
            cliponaxis=False,
            textfont={"color": "#E2E8F0", "size": 12, "family": "JetBrains Mono, monospace"},
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": "Global Feature Importance (%)", "font": {"size": 15, "color": "#E2E8F0"}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E2E8F0"},
        height=430,
        margin={"l": 20, "r": 36, "t": 44, "b": 65},
        xaxis={
            "range": [0, max_score * 1.24],
            "title": {"text": "Relative Importance (%)", "standoff": 14},
            "automargin": True,
            "gridcolor": "rgba(148, 163, 184, 0.12)",
            "tickfont": {"color": "#94A3B8"},
        },
        yaxis={
            "title": "",
            "automargin": True,
            "gridcolor": "rgba(148, 163, 184, 0.10)",
            "tickfont": {"color": "#E2E8F0"},
        },
    )
    return fig


def build_confusion_matrix_chart(conf_matrix: list[list[int]]) -> go.Figure:
    """Create a transparent Plotly Confusion Matrix heatmap with non-clipping axis labels."""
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
            textfont={"size": 13, "color": "#F8FAFC", "family": "JetBrains Mono, monospace"},
            colorscale=[[0.0, "#071426"], [0.45, "#0E7490"], [1.0, "#10B981"]],
            showscale=True,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": "Holdout Test Confusion Matrix", "font": {"size": 15, "color": "#E2E8F0"}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E2E8F0"},
        height=430,
        margin={"l": 20, "r": 30, "t": 44, "b": 65},
        xaxis={
            "title": {"text": "Predicted Class", "standoff": 14},
            "side": "bottom",
            "automargin": True,
            "tickfont": {"color": "#E2E8F0"},
        },
        yaxis={
            "title": {"text": "Actual Class", "standoff": 12},
            "autorange": "reversed",
            "automargin": True,
            "tickfont": {"color": "#E2E8F0"},
        },
    )
    return fig


def render_model_intelligence_tab(metrics: dict[str, Any]) -> None:
    """Tab 4: Model performance KPIs, algorithm comparison, and explainability plots."""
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
        with st.container(border=True):
            st.plotly_chart(
                build_feature_importance_chart(metrics["feature_importances"]),
                key="analytics_feature_importance",
            )
    with viz_col2:
        with st.container(border=True):
            st.plotly_chart(
                build_confusion_matrix_chart(metrics["confusion_matrix"]),
                key="analytics_confusion_matrix",
            )


def _queue_noc_starter_prompt(prompt_text: str) -> None:
    """Callback queuing a one-click starter prompt for Tab 5 AI NOC Assistant."""
    st.session_state["queued_noc_prompt"] = prompt_text


def _clear_noc_chat_history() -> None:
    """Callback clearing the live NOC Assistant conversation history."""
    st.session_state["noc_chat_history"] = []
    st.session_state.pop("queued_noc_prompt", None)


def render_ai_assistant_tab(
    gemini_assistant: NetPulseGeminiAssistant,
    telemetry_input: dict[str, Any],
    prediction: dict[str, Any],
) -> None:
    """Tab 5: Dedicated Marathi / English AI NOC Co-Pilot synced with Tab 2 live telemetry."""
    if "noc_chat_history" not in st.session_state:
        st.session_state["noc_chat_history"] = []

    col_ctx, col_chat = st.columns([0.32, 0.68], gap="large")

    with col_ctx:
        with st.container(border=True):
            render_html(
                """
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.4rem; margin-bottom:0.75rem;">
                    <span style="font-weight:700; font-size:1rem; color:#F8FAFC;">📡 Live Synced Telemetry Context</span>
                    <span class="np-sync-badge"><span class="live-dot"></span>SYNCED WITH SIMULATOR</span>
                </div>
                """
            )
            status = prediction["predicted_status"]
            risk_score = prediction["risk_score"]
            status_color = STATUS_COLORS[status]
            banner_cls = "status-normal" if status == "Normal" else ("status-warning" if status == "Warning" else "status-critical")
            banner_label = "HEALTHY" if status == "Normal" else ("WARNING" if status == "Warning" else "CRITICAL")

            render_html(
                f"""
                <div class="status-banner {banner_cls}" style="padding:0.8rem 1rem; margin-bottom:0.75rem;">
                    <div>
                        <div style="font-size:0.72rem; color:#94A3B8; text-transform:uppercase;">Live Status</div>
                        <div class="np-mono" style="font-size:1.15rem; font-weight:800; color:{status_color};">{banner_label}</div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:0.72rem; color:#94A3B8; text-transform:uppercase;">Risk Score</div>
                        <div class="np-mono" style="font-size:1.1rem; font-weight:800; color:{status_color};">{risk_score:.1f} / 100</div>
                    </div>
                </div>
                """
            )

            kv_rows = [
                ("CPU Usage", f"{float(telemetry_input['cpu_usage_pct']):.1f}%"),
                ("Memory Usage", f"{float(telemetry_input['memory_usage_pct']):.1f}%"),
                ("Server Temp", f"{float(telemetry_input['server_temp_c']):.1f}°C"),
                ("Bandwidth Util", f"{float(telemetry_input['bandwidth_util_pct']):.1f}%"),
                ("Packet Loss", f"{float(telemetry_input['packet_loss_pct']):.2f}%"),
                ("Latency", f"{float(telemetry_input['network_latency_ms']):.1f} ms"),
                ("RTSP Streams", f"{int(telemetry_input['active_camera_streams'])}"),
                ("UPS Load", f"{float(telemetry_input['ups_load_pct']):.1f}%"),
            ]
            kv_html = "".join(
                f'<div class="np-telemetry-kv"><span style="color:#94A3B8;">{k}</span><span class="np-mono" style="color:#F8FAFC; font-weight:600;">{v}</span></div>'
                for k, v in kv_rows
            )
            render_html(f'<div style="margin-bottom:0.8rem;">{kv_html}</div>')

            st.button(
                "🗑️ Clear Chat",
                key="clear_noc_chat_btn",
                on_click=_clear_noc_chat_history,
                width="stretch",
            )

    with col_chat:
        with st.container(border=True):
            st.markdown("#### 💬 NetPulse AI Co-Pilot (Marathi / English)")
            if not gemini_assistant.is_configured:
                render_html(
                    '<div class="np-amber-notice" style="margin-bottom:0.75rem;">Gemini API key not configured. Add <code>GEMINI_API_KEY</code> to <code>.env</code> or Streamlit Secrets to enable live AI replies.</div>'
                )

            starter_prompts = [
                "Ha alert ka alay? Sopya Marathit samjav",
                "Junior technician sathi step-by-step fix sang",
                "Explain current risk & business impact in English",
                "Boss sathi 3-line WhatsApp status update lihun de",
            ]
            row1_col1, row1_col2 = st.columns(2, gap="small")
            row2_col1, row2_col2 = st.columns(2, gap="small")
            starter_slots = [row1_col1, row1_col2, row2_col1, row2_col2]
            for idx, (slot, prompt_text) in enumerate(zip(starter_slots, starter_prompts)):
                with slot:
                    st.button(
                        prompt_text,
                        key=f"noc_starter_btn_{idx}",
                        on_click=_queue_noc_starter_prompt,
                        args=(prompt_text,),
                        width="stretch",
                    )

            queued_prompt = st.session_state.pop("queued_noc_prompt", None)
            if queued_prompt:
                prior_history = list(st.session_state["noc_chat_history"])
                with st.spinner("NetPulse AI Co-Pilot is analyzing live telemetry..."):
                    ai_reply = gemini_assistant.chat_noc_assistant(
                        user_message=queued_prompt,
                        chat_history=prior_history,
                        telemetry=telemetry_input,
                        prediction=prediction,
                    )
                st.session_state["noc_chat_history"].append({"role": "user", "content": queued_prompt})
                st.session_state["noc_chat_history"].append({"role": "assistant", "content": ai_reply})

            if not st.session_state["noc_chat_history"]:
                st.caption("Ask anything about the live telemetry state in Marathi, Romanized Marathi, or English.")

            for msg in st.session_state["noc_chat_history"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            user_typed = st.chat_input(
                "Vichara Marathi, Hinglish kiva English madhe...",
                key="noc_copilot_chat_input",
            )
            if user_typed:
                with st.chat_message("user"):
                    st.markdown(user_typed)
                prior_history = list(st.session_state["noc_chat_history"])
                with st.chat_message("assistant"):
                    with st.spinner("NetPulse AI Co-Pilot is analyzing live telemetry..."):
                        ai_reply = gemini_assistant.chat_noc_assistant(
                            user_message=user_typed,
                            chat_history=prior_history,
                            telemetry=telemetry_input,
                            prediction=prediction,
                        )
                    st.markdown(ai_reply)
                st.session_state["noc_chat_history"].append({"role": "user", "content": user_typed})
                st.session_state["noc_chat_history"].append({"role": "assistant", "content": ai_reply})


def render_footer() -> None:
    """Render custom enterprise NetPulse AI glassmorphic footer bar."""
    render_html(
        f"""
        <div class="np-footer">
            <div class="np-footer-brand">
                {get_logo_svg(22, uid="ftr")}
                <span>NetPulse AI — Predictive Infrastructure Intelligence</span>
            </div>
            <div class="np-mono">
                Scikit-Learn Ensemble • Hybrid NOC Guardrails • Real-Time Telemetry
            </div>
            <div>
                © 2026 NetPulse AI • Smart City ICCC &amp; Data Center Operations
            </div>
        </div>
        """
    )


def main() -> None:
    load_styles()

    try:
        predictor = load_predictor()
        metrics = load_metrics()
    except FileNotFoundError as exc:
        st.error(
            f"Required model artifact missing: {exc}. "
            "Run `python data/generate_dataset.py` and `python src/train_model.py` first."
        )
        return

    gemini_assistant = load_gemini_assistant()
    render_top_header(metrics, gemini_assistant)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "🏠 Command Home",
            "🎛️ Live Telemetry Simulator",
            "📂 Batch Log Scanner",
            "📊 Model Intelligence",
            "🤖 AI NOC Assistant",
        ]
    )

    with tab1:
        render_command_home_tab(metrics)

    with tab2:
        live_telemetry, live_prediction = render_live_simulator_tab(predictor, gemini_assistant)

    with tab3:
        render_batch_scanner_tab(predictor)

    with tab4:
        render_model_intelligence_tab(metrics)

    with tab5:
        render_ai_assistant_tab(gemini_assistant, live_telemetry, live_prediction)

    render_footer()


if __name__ == "__main__":
    main()
