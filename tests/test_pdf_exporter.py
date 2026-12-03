"""Unit tests for NetPulse AI executive PDF incident report exporter."""

from __future__ import annotations

from src.pdf_exporter import build_incident_report_pdf, sanitize_pdf_text


def test_sanitize_pdf_text_handles_unicode_punctuation() -> None:
    raw = "⚡ Alert — Temp ≥ 85.5°C • Latency → 270ms"
    cleaned = sanitize_pdf_text(raw)
    assert "85.5°C" in cleaned
    assert ">= 85.5°C" in cleaned
    assert "-> 270ms" in cleaned
    # Must encode cleanly as latin-1 without raising
    cleaned.encode("latin-1")


def test_build_incident_report_pdf_outputs_valid_pdf_bytes() -> None:
    report = {
        "incident_id": "INC-20261203-A1B2",
        "severity": "P1 - CRITICAL",
        "generated_at": "2026-12-03 18:50:00",
        "report_markdown": (
            "### Executive Summary\n"
            "Critical thermal & network degradation detected on **ICCC-CORE-01**.\n\n"
            "### Telemetry & Violated Thresholds Table\n"
            "| Metric | Value | Threshold |\n"
            "|---|---|---|\n"
            "| Server Temp | 85.5°C | >= 82°C |\n"
            "| Packet Loss | 11.00% | >= 5% |\n\n"
            "### Recommended NOC Action Plan & ETA\n"
            "1. Dispatch facilities team for CRAC inspection (ETA: 10 mins).\n"
            "- Trigger HSRP/LACP fiber failover to backup ring.\n"
        ),
    }
    telemetry = {
        "cpu_usage_pct": 84.0,
        "memory_usage_pct": 74.0,
        "server_temp_c": 85.5,
        "bandwidth_util_pct": 58.0,
        "packet_loss_pct": 11.0,
        "network_latency_ms": 270.0,
        "active_camera_streams": 1480,
        "ups_load_pct": 81.0,
    }
    prediction = {
        "predicted_status": "Critical",
        "risk_score": 96.8,
        "decision_source": "Hybrid ML + NOC Safety Guardrail",
    }

    pdf_bytes = build_incident_report_pdf(
        report=report,
        telemetry=telemetry,
        prediction=prediction,
        manager_name="NOC Operations Manager",
        cluster_id="ICCC-CORE-01",
    )

    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1500
