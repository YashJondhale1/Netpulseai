"""Google Gemini AI integration for NetPulse AI (Executive Incident Reports & NOC Co-Pilot)."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


PRIMARY_MODEL = "gemini-2.5-flash"
FALLBACK_MODEL = "gemini-2.0-flash"
MODEL_CANDIDATES: tuple[str, ...] = (
    PRIMARY_MODEL,
    FALLBACK_MODEL,
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
)

SEVERITY_MAP: dict[str, str] = {
    "Critical": "P1 - CRITICAL",
    "Warning": "P2 - WARNING",
    "Normal": "P3 - INFO",
}


class IncidentReportPayload(BaseModel):
    """Structured schema enforced for Gemini incident report & email generation."""

    report_markdown: str = Field(
        description=(
            "Complete executive Markdown incident report containing: Executive Summary, "
            "Root Cause Analysis grounded strictly in the 8 telemetry metrics, "
            "Violated Thresholds Table, Immediate Business/CCTV Impact, and Recommended NOC Action Plan & ETA."
        )
    )
    email_subject: str = Field(
        description="Crisp, urgent manager-ready email subject line grounded in cluster ID, severity, and Risk Score."
    )
    email_body: str = Field(
        description="Formal, concise ready-to-send email addressed to the specified manager with key metrics and next steps."
    )


def resolve_gemini_api_key(dotenv_path: Path | None = None) -> str | None:
    """Resolve GEMINI_API_KEY safely from st.secrets first, then local .env / environment."""
    # 1. Streamlit Community Cloud secrets
    try:
        import streamlit as st

        secret_val = st.secrets.get("GEMINI_API_KEY")
        if isinstance(secret_val, str) and secret_val.strip() and secret_val.strip() != "your_api_key_here":
            return secret_val.strip()
    except Exception:
        pass

    # 2. Local .env fallback via python-dotenv
    project_root = Path(__file__).resolve().parent.parent
    env_file = dotenv_path or (project_root / ".env")
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)

    env_val = os.getenv("GEMINI_API_KEY", "").strip()
    if env_val and env_val != "your_api_key_here":
        return env_val
    return None


def _build_incident_id(telemetry: dict[str, Any], cluster_id: str) -> str:
    """Generate a deterministic short incident ID from timestamp date, cluster, and telemetry."""
    date_part = datetime.now().strftime("%Y%m%d")
    digest_input = f"{cluster_id}:{json.dumps(telemetry, sort_keys=True)}".encode("utf-8")
    suffix = hashlib.sha256(digest_input).hexdigest()[:4].upper()
    return f"INC-{date_part}-{suffix}"


def _format_telemetry_snapshot(telemetry: dict[str, Any], prediction: dict[str, Any]) -> str:
    """Serialize live telemetry and prediction facts for strict grounding."""
    status = prediction.get("predicted_status", "Unknown")
    probs = prediction.get("probabilities", {})
    confidence = float(probs.get(status, 0.0)) * 100.0
    violated = prediction.get("violated_thresholds", [])
    recommendations = prediction.get("recommendations", [])

    lines = [
        "=== LIVE NETPULSE AI TELEMETRY SNAPSHOT ===",
        f"- cpu_usage_pct: {float(telemetry.get('cpu_usage_pct', 0.0)):.2f}%",
        f"- memory_usage_pct: {float(telemetry.get('memory_usage_pct', 0.0)):.2f}%",
        f"- server_temp_c: {float(telemetry.get('server_temp_c', 0.0)):.2f}°C",
        f"- bandwidth_util_pct: {float(telemetry.get('bandwidth_util_pct', 0.0)):.2f}%",
        f"- packet_loss_pct: {float(telemetry.get('packet_loss_pct', 0.0)):.2f}%",
        f"- network_latency_ms: {float(telemetry.get('network_latency_ms', 0.0)):.2f} ms",
        f"- active_camera_streams: {int(telemetry.get('active_camera_streams', 0))} RTSP streams",
        f"- ups_load_pct: {float(telemetry.get('ups_load_pct', 0.0)):.2f}%",
        "",
        "=== ML + NOC SAFETY GUARDRAIL ASSESSMENT ===",
        f"- Final Operational Status: {status}",
        f"- Risk Score: {float(prediction.get('risk_score', 0.0)):.2f} / 100",
        f"- Model Confidence ({status}): {confidence:.1f}%",
        f"- Decision Source: {prediction.get('decision_source', 'ML Predictive Engine')}",
        f"- Violated Thresholds ({len(violated)}): {'; '.join(violated) if violated else 'None'}",
        f"- Engineering Playbook Steps: {'; '.join(recommendations) if recommendations else 'Nominal monitoring'}",
    ]
    return "\n".join(lines)


class NetPulseGeminiAssistant:
    """Wrapper around official google-genai SDK for NOC incident reporting and multilingual chat."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key if api_key is not None else resolve_gemini_api_key()
        self.client: genai.Client | None = None
        self.init_error: str | None = None

        if self.api_key:
            self.client = self._create_client(self.api_key)

    @property
    def is_configured(self) -> bool:
        """Return True when a Gemini API key and client are ready."""
        return bool(self.api_key and self.client is not None)

    def _create_client(self, api_key: str) -> genai.Client | None:
        """Initialize google.genai.Client supporting both AQ. Vertex AI and AIza keys."""
        if api_key.startswith("AQ."):
            try:
                return genai.Client(vertexai=True, api_key=api_key)
            except Exception as exc:
                self.init_error = str(exc)
                try:
                    return genai.Client(api_key=api_key)
                except Exception as fallback_exc:
                    self.init_error = str(fallback_exc)
                    return None
        try:
            return genai.Client(api_key=api_key)
        except Exception as exc:
            self.init_error = str(exc)
            return None

    def _generate_with_fallback(
        self,
        contents: Any,
        config: types.GenerateContentConfig,
    ) -> tuple[str, str]:
        """Call Gemini using PRIMARY_MODEL with fallback to FALLBACK_MODEL and standard client."""
        if not self.is_configured or self.client is None:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        clients_to_try: list[genai.Client] = [self.client]
        if self.api_key and self.api_key.startswith("AQ."):
            try:
                clients_to_try.append(genai.Client(api_key=self.api_key))
            except Exception:
                pass

        last_error: Exception | None = None
        for client in clients_to_try:
            for model_name in MODEL_CANDIDATES:
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=config,
                    )
                    text = getattr(response, "text", None)
                    if text and str(text).strip():
                        return str(text).strip(), model_name
                except Exception as exc:
                    last_error = exc
                    err_str = str(exc)
                    # If this client lacks auth/service permission (e.g. Vertex API disabled), switch client immediately
                    if "403" in err_str or "401" in err_str or "PERMISSION_DENIED" in err_str or "UNAUTHENTICATED" in err_str:
                        break
                    continue

        if last_error is not None:
            raise last_error
        raise RuntimeError("Gemini returned an empty response.")

    @staticmethod
    def _parse_json_payload(raw_text: str) -> dict[str, Any]:
        """Parse JSON safely even if wrapped in markdown code fences."""
        cleaned = raw_text.strip()
        fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if fence_match:
            cleaned = fence_match.group(1).strip()
        return json.loads(cleaned)

    def generate_incident_report_and_email(
        self,
        telemetry: dict[str, Any],
        prediction: dict[str, Any],
        manager_name: str = "NOC Operations Manager",
        cluster_id: str = "ICCC-CORE-01",
    ) -> dict[str, Any]:
        """Generate an executive Incident Report and ready-to-send Manager Email."""
        status = prediction.get("predicted_status", "Normal")
        severity = SEVERITY_MAP.get(status, "P3 - INFO")
        incident_id = _build_incident_id(telemetry, cluster_id)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        risk_score = float(prediction.get("risk_score", 0.0))

        if not self.is_configured:
            return {
                "ok": False,
                "incident_id": incident_id,
                "severity": severity,
                "generated_at": timestamp,
                "error": (
                    "Gemini AI key not configured. Add `GEMINI_API_KEY` to `.env` or Streamlit Secrets "
                    "to enable AI-generated Incident Reports & Emails. All ML predictions remain 100% operational."
                ),
            }

        snapshot = _format_telemetry_snapshot(telemetry, prediction)
        recipient = manager_name.strip() or "NOC Operations Manager"
        site = cluster_id.strip() or "ICCC-CORE-01"

        prompt = (
            f"You are a Principal NOC Incident Commander for NetPulse AI managing Smart City Surveillance & ICCC infrastructure.\n"
            f"Generate an Executive Incident Report and a Manager Escalation Email for:\n"
            f"- Incident ID: {incident_id}\n"
            f"- Severity: {severity}\n"
            f"- Cluster / Site ID: {site}\n"
            f"- Recipient Manager: {recipient}\n"
            f"- Timestamp: {timestamp}\n\n"
            f"{snapshot}\n\n"
            f"STRICT RULES:\n"
            f"1. Ground 100% of numbers strictly in the telemetry snapshot above. Never invent any metrics or percentages.\n"
            f"2. `report_markdown` MUST include these sections using Markdown headings:\n"
            f"   - **Executive Summary**\n"
            f"   - **Root Cause Analysis** (referencing only the 8 telemetry metrics)\n"
            f"   - **Telemetry & Violated Thresholds Table** (Markdown table)\n"
            f"   - **Immediate Business & Smart City CCTV Impact**\n"
            f"   - **Recommended NOC Action Plan & ETA**\n"
            f"3. `email_subject` must look like `[P1 CRITICAL] {site} Outage Risk Detected (Risk Score: {risk_score:.1f}/100)` adapted to severity `{severity}`.\n"
            f"4. `email_body` must be addressed to `Dear {recipient},`, concise, formal, and include key metrics, status, and immediate next steps.\n"
            f"Return valid JSON matching the schema."
        )

        config = types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=IncidentReportPayload,
        )

        try:
            raw_text, model_used = self._generate_with_fallback(contents=prompt, config=config)
            parsed = self._parse_json_payload(raw_text)
            return {
                "ok": True,
                "incident_id": incident_id,
                "severity": severity,
                "generated_at": timestamp,
                "model_used": model_used,
                "report_markdown": str(parsed["report_markdown"]).strip(),
                "email_subject": str(parsed["email_subject"]).strip(),
                "email_body": str(parsed["email_body"]).strip(),
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "incident_id": incident_id,
                "severity": severity,
                "generated_at": timestamp,
                "error": (
                    f"Gemini AI could not generate the report right now ({type(exc).__name__}: {exc}). "
                    "Please verify your API key/quota; core ML diagnostics remain fully active."
                ),
            }

    def chat_noc_assistant(
        self,
        user_message: str,
        chat_history: list[dict[str, str]],
        telemetry: dict[str, Any],
        prediction: dict[str, Any],
    ) -> str:
        """Respond to NOC operator questions in Marathi, Romanized Marathi, or English."""
        if not self.is_configured:
            return (
                "⚠️ **Gemini AI Key Needed:** Add `GEMINI_API_KEY` to `.env` or Streamlit Secrets to chat with the "
                "NetPulse AI Co-Pilot. Live ML predictions and NOC Playbook steps remain 100% active."
            )

        snapshot = _format_telemetry_snapshot(telemetry, prediction)
        system_instruction = (
            "You are the NetPulse AI NOC Co-Pilot supporting Smart City ICCC & Data Center operators.\n"
            "Always base your explanation strictly on the LIVE TELEMETRY SNAPSHOT below—do not invent numbers.\n\n"
            f"{snapshot}\n\n"
            "LANGUAGE MATCHING RULE (CRITICAL):\n"
            "- If the operator writes in Marathi (Devanagari script), reply in clear, simple everyday Marathi.\n"
            "- If the operator writes in Romanized Marathi / Hinglish (e.g., 'Ha alert ka alay? Sopya Marathit samjav', "
            "'Junior technician sathi step-by-step fix sang'), reply in clear, friendly Romanized Marathi.\n"
            "- If the operator writes in English, reply in crisp technical/plain English.\n\n"
            "RESPONSE STYLE:\n"
            "- Keep answers practical, structured with short bullet points, and cite the exact live numbers "
            "(for example: 'Server Rack Temperature 85.5°C var gelay jo 82°C chya safe limit peksha jasta ahe')."
        )

        contents: list[types.Content] = []
        for turn in chat_history[-8:]:
            role = "user" if turn.get("role") == "user" else "model"
            msg_text = str(turn.get("content", "")).strip()
            if msg_text:
                contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part.from_text(text=msg_text)],
                    )
                )

        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_message.strip())],
            )
        )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.35,
        )

        try:
            reply_text, _ = self._generate_with_fallback(contents=contents, config=config)
            return reply_text
        except Exception as exc:
            return (
                f"⚠️ **Gemini AI Temporarily Unavailable** (`{type(exc).__name__}: {exc}`). "
                "Please check your API key or quota; all ML telemetry diagnostics remain active."
            )
