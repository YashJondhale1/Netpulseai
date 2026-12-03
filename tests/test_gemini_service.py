"""Mocked unit tests for NetPulse AI Gemini service module (no live API calls)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.gemini_service import NetPulseGeminiAssistant


SAMPLE_TELEMETRY = {
    "cpu_usage_pct": 84.0,
    "memory_usage_pct": 74.0,
    "server_temp_c": 85.5,
    "bandwidth_util_pct": 58.0,
    "packet_loss_pct": 11.0,
    "network_latency_ms": 270.0,
    "active_camera_streams": 1480,
    "ups_load_pct": 81.0,
}

SAMPLE_PREDICTION = {
    "predicted_status": "Critical",
    "status_code": 2,
    "ml_predicted_status": "Critical",
    "decision_source": "Hybrid ML + NOC Safety Guardrail",
    "probabilities": {"Normal": 0.01, "Warning": 0.04, "Critical": 0.95},
    "risk_score": 96.8,
    "violated_thresholds": [
        "Server Rack Temperature (server_temp_c=85.50°C >= Critical 82°C)",
        "Packet Loss (packet_loss_pct=11.00% >= Critical 5%)",
        "Network Latency (network_latency_ms=270.00ms >= Critical 180ms)",
    ],
    "critical_violations": [
        "Server Rack Temperature (server_temp_c=85.50°C >= Critical 82°C)",
    ],
    "warning_violations": [],
    "recommendations": [
        "Dispatch facilities team for immediate CRAC cooling inspection.",
    ],
}


def test_missing_api_key_fails_gracefully() -> None:
    """Missing API key must never raise uncaught exceptions."""
    assistant = NetPulseGeminiAssistant(api_key="")
    assert not assistant.is_configured

    report = assistant.generate_incident_report_and_email(
        telemetry=SAMPLE_TELEMETRY,
        prediction=SAMPLE_PREDICTION,
        manager_name="Amit Deshmukh",
        cluster_id="ICCC-CORE-01",
    )
    assert report["ok"] is False
    assert report["severity"] == "P1 - CRITICAL"
    assert report["incident_id"].startswith("INC-")
    assert "GEMINI_API_KEY" in report["error"]

    reply = assistant.chat_noc_assistant(
        user_message="Ha alert ka alay?",
        chat_history=[],
        telemetry=SAMPLE_TELEMETRY,
        prediction=SAMPLE_PREDICTION,
    )
    assert isinstance(reply, str)
    assert "GEMINI_API_KEY" in reply


def test_aq_key_routes_to_vertex_with_safe_fallback() -> None:
    """AQ. keys attempt vertexai=True first and safely fall back to standard client."""
    fake_vertex_client = MagicMock()
    with patch("src.gemini_service.genai.Client", return_value=fake_vertex_client) as mock_client:
        assistant = NetPulseGeminiAssistant(api_key="AQ.test-vertex-key")
        assert assistant.is_configured
        mock_client.assert_called_once_with(vertexai=True, api_key="AQ.test-vertex-key")

    fake_standard_client = MagicMock()
    with patch(
        "src.gemini_service.genai.Client",
        side_effect=[RuntimeError("Vertex init failed"), fake_standard_client],
    ) as mock_client:
        assistant = NetPulseGeminiAssistant(api_key="AQ.test-vertex-key")
        assert assistant.is_configured
        assert assistant.client is fake_standard_client
        assert mock_client.call_count == 2
        assert mock_client.call_args_list[0].kwargs == {"vertexai": True, "api_key": "AQ.test-vertex-key"}
        assert mock_client.call_args_list[1].kwargs == {"api_key": "AQ.test-vertex-key"}


def test_report_and_chat_prompts_include_live_telemetry_and_risk_score() -> None:
    """Report and chat requests inject exact live telemetry values and Risk Score."""
    mock_client = MagicMock()
    mock_payload = {
        "report_markdown": "### Executive Summary\nRack thermal & packet loss breach detected.",
        "email_subject": "[P1 CRITICAL] ICCC-CORE-01 Outage Risk Detected (Risk Score: 96.8/100)",
        "email_body": "Dear Amit Deshmukh,\n\nImmediate CRAC & fiber inspection required.",
    }
    mock_client.models.generate_content.return_value = SimpleNamespace(text=json.dumps(mock_payload))

    with patch("src.gemini_service.genai.Client", return_value=mock_client):
        assistant = NetPulseGeminiAssistant(api_key="AIza-test-key")
        report = assistant.generate_incident_report_and_email(
            telemetry=SAMPLE_TELEMETRY,
            prediction=SAMPLE_PREDICTION,
            manager_name="Amit Deshmukh",
            cluster_id="ICCC-CORE-01",
        )

    assert report["ok"] is True
    assert report["email_subject"] == mock_payload["email_subject"]
    assert "Executive Summary" in report["report_markdown"]

    report_call = mock_client.models.generate_content.call_args.kwargs
    report_prompt = report_call["contents"]
    assert "85.50°C" in report_prompt
    assert "11.00%" in report_prompt
    assert "270.00 ms" in report_prompt
    assert "96.80 / 100" in report_prompt
    assert "Amit Deshmukh" in report_prompt

    # Verify chat assistant injects live telemetry & Risk Score into system_instruction
    mock_client.models.generate_content.reset_mock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="Tumcha Server Rack Temperature 85.50°C var gelay."
    )

    chat_reply = assistant.chat_noc_assistant(
        user_message="Ha alert ka alay? Sopya Marathit samjav",
        chat_history=[{"role": "user", "content": "Status kay ahe?"}, {"role": "assistant", "content": "Critical ahe."}],
        telemetry=SAMPLE_TELEMETRY,
        prediction=SAMPLE_PREDICTION,
    )

    assert "85.50°C" in chat_reply
    chat_call = mock_client.models.generate_content.call_args.kwargs
    sys_instruction = str(chat_call["config"].system_instruction)
    assert "85.50°C" in sys_instruction
    assert "11.00%" in sys_instruction
    assert "270.00 ms" in sys_instruction
    assert "96.80 / 100" in sys_instruction
    assert "Romanized Marathi" in sys_instruction
