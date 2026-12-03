"""Inference wrapper, Hybrid NOC Safety Guardrail, and diagnostics advisor for NetPulse AI."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


STATUS_LABELS: dict[int, str] = {0: "Normal", 1: "Warning", 2: "Critical"}

FEATURE_COLUMNS: list[str] = [
    "cpu_usage_pct",
    "memory_usage_pct",
    "server_temp_c",
    "bandwidth_util_pct",
    "packet_loss_pct",
    "network_latency_ms",
    "active_camera_streams",
    "ups_load_pct",
]

# Hard safety thresholds guaranteed to escalate final status to Critical (min Risk Score >= 82)
HARD_CRITICAL_THRESHOLDS: dict[str, float] = {
    "packet_loss_pct": 5.0,
    "network_latency_ms": 180.0,
    "server_temp_c": 82.0,
    "cpu_usage_pct": 94.0,
    "bandwidth_util_pct": 94.0,
    "ups_load_pct": 92.0,
}

# Engineering thresholds: (warning_threshold, critical_threshold, unit, label, recommendation)
THRESHOLD_RULES: dict[str, tuple[float, float, str, str, str]] = {
    "cpu_usage_pct": (
        75.0,
        94.0,
        "%",
        "CPU Utilization",
        "Throttle non-critical video analytics jobs and rebalance VM/container compute workloads across ICCC cluster nodes.",
    ),
    "memory_usage_pct": (
        78.0,
        92.0,
        "%",
        "Memory Utilization",
        "Inspect VMS buffer caches for memory leaks, clear stale RTSP frame queues, and migrate high-memory services to standby hosts.",
    ),
    "server_temp_c": (
        65.0,
        82.0,
        "°C",
        "Server Rack Temperature",
        "Dispatch facilities team for immediate CRAC cooling inspection, verify cold-aisle airflow/chiller state, and shed thermal load.",
    ),
    "bandwidth_util_pct": (
        78.0,
        94.0,
        "%",
        "Uplink Bandwidth Utilization",
        "Initiate HSRP/LACP fiber failover prep, enforce QoS DSCP prioritization for PTZ/ANPR feeds, and cap secondary mirror traffic.",
    ),
    "packet_loss_pct": (
        1.5,
        5.0,
        "%",
        "Packet Loss",
        "Inspect SFP+ optical transceiver levels and core switch interfaces; trigger HSRP/LACP fiber failover prep to backup ring.",
    ),
    "network_latency_ms": (
        85.0,
        180.0,
        "ms",
        "Network Latency",
        "Audit BGP/OSPF routing convergence and congested aggregation links; reroute ICCC surveillance streams onto low-latency paths.",
    ),
    "active_camera_streams": (
        1750.0,
        2250.0,
        "streams",
        "Active RTSP Camera Streams",
        "Execute VMS camera stream load balancing across secondary NVR recording nodes and temporarily step down non-priority stream bitrates.",
    ),
    "ups_load_pct": (
        75.0,
        92.0,
        "%",
        "UPS Load",
        "Perform immediate UPS backup check, verify generator auto-transfer readiness, and balance PDU phases across redundant power feeds.",
    ),
}


class DowntimePredictor:
    """Loads the trained NetPulse AI pipeline and produces Hybrid ML + Guardrail diagnostics."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.project_root = Path(__file__).resolve().parent.parent
        resolved_path = Path(model_path) if model_path is not None else (self.project_root / "models" / "downtime_model.joblib")
        if not resolved_path.is_absolute():
            resolved_path = self.project_root / resolved_path

        if not resolved_path.exists():
            raise FileNotFoundError(f"Trained model artifact not found at: {resolved_path}")

        self.model_path = resolved_path
        self.pipeline = joblib.load(self.model_path)

    @staticmethod
    def _validate_record(record: Mapping[str, Any]) -> dict[str, float]:
        missing = [col for col in FEATURE_COLUMNS if col not in record]
        if missing:
            raise ValueError(f"Missing required telemetry features: {missing}")
        return {col: float(record[col]) for col in FEATURE_COLUMNS}

    @staticmethod
    def _validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required telemetry columns: {missing}")
        return df[FEATURE_COLUMNS].astype(float)

    @staticmethod
    def _evaluate_thresholds(
        row: Mapping[str, float],
    ) -> tuple[list[str], list[str], list[str], list[str]]:
        violated: list[str] = []
        recommendations: list[str] = []
        critical_breaches: list[str] = []
        warning_breaches: list[str] = []

        for feature in FEATURE_COLUMNS:
            warn_th, crit_th, unit, label, rec = THRESHOLD_RULES[feature]
            val = float(row[feature])
            if val >= crit_th:
                msg = f"{label} ({feature}={val:.2f}{unit} >= Critical {crit_th:g}{unit})"
                violated.append(msg)
                critical_breaches.append(msg)
                recommendations.append(rec)
            elif val >= warn_th:
                msg = f"{label} ({feature}={val:.2f}{unit} >= Warning {warn_th:g}{unit})"
                violated.append(msg)
                warning_breaches.append(msg)
                recommendations.append(rec)

        return violated, recommendations, critical_breaches, warning_breaches

    def _build_result(
        self,
        row: Mapping[str, float],
        pred_code: int,
        proba_vector: np.ndarray,
    ) -> dict[str, Any]:
        # Normalize probabilities explicitly so floating-point rounding always sums to 1.0
        probs = np.asarray(proba_vector, dtype=float)
        prob_sum = float(probs.sum())
        if prob_sum > 0:
            probs = probs / prob_sum

        classes = list(self.pipeline.classes_)
        prob_map: dict[str, float] = {"Normal": 0.0, "Warning": 0.0, "Critical": 0.0}
        for idx, cls_id in enumerate(classes):
            prob_map[STATUS_LABELS[int(cls_id)]] = float(probs[idx])

        ml_risk_score = float(
            np.clip(
                0.0 * prob_map["Normal"] + 45.0 * prob_map["Warning"] + 100.0 * prob_map["Critical"],
                0.0,
                100.0,
            )
        )

        violated, recommendations, critical_breaches, warning_breaches = self._evaluate_thresholds(row)
        ml_code = int(pred_code)
        ml_status = STATUS_LABELS[ml_code]

        hard_critical_breached = any(
            float(row[feat]) >= thresh for feat, thresh in HARD_CRITICAL_THRESHOLDS.items()
        ) or bool(critical_breaches)

        # Deterministic Hybrid NOC Safety Guardrail guarantees banner, risk score, and alerts never contradict
        if hard_critical_breached:
            final_code = 2
            guardrail_floor = min(100.0, 82.0 + 3.0 * max(0, len(critical_breaches) - 1))
            risk_score = max(ml_risk_score, guardrail_floor)
            decision_source = "Hybrid ML + NOC Safety Guardrail"
        elif warning_breaches and ml_code == 0:
            final_code = 1
            guardrail_floor = min(68.0, 50.0 + 4.0 * max(0, len(warning_breaches) - 1))
            risk_score = max(ml_risk_score, guardrail_floor)
            decision_source = "Hybrid ML + NOC Safety Guardrail"
        else:
            final_code = ml_code
            risk_score = ml_risk_score
            if final_code == 2:
                risk_score = max(risk_score, 70.0)
            elif final_code == 1:
                risk_score = max(risk_score, 40.0)
            decision_source = "ML Predictive Engine"

        status_label = STATUS_LABELS[final_code]

        if not recommendations:
            if status_label == "Normal":
                recommendations = [
                    "All telemetry within nominal operating envelope; continue automated NetPulse AI polling."
                ]
            elif status_label == "Warning":
                recommendations = [
                    "Compound telemetry drift detected; monitor CRAC cooling, uplink utilization, and VMS node headroom closely."
                ]
            else:
                recommendations = [
                    "Compound failure risk detected; initiate ICCC incident triage, check CRAC cooling, fiber uplinks, and UPS backup readiness."
                ]

        return {
            "predicted_status": status_label,
            "status_code": final_code,
            "ml_predicted_status": ml_status,
            "decision_source": decision_source,
            "probabilities": prob_map,
            "risk_score": round(float(np.clip(risk_score, 0.0, 100.0)), 2),
            "violated_thresholds": violated,
            "critical_violations": critical_breaches,
            "warning_violations": warning_breaches,
            "recommendations": recommendations,
        }

    def predict(self, data: Mapping[str, Any] | pd.DataFrame) -> dict[str, Any] | list[dict[str, Any]]:
        """Predict downtime risk for either a single telemetry dict or a DataFrame batch."""
        if isinstance(data, pd.DataFrame):
            return self.predict_batch(data)
        if isinstance(data, Mapping):
            return self.predict_single(data)
        raise TypeError("Input must be a mapping (dict) or pandas DataFrame.")

    def predict_single(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Run single-record inference from a telemetry dictionary."""
        clean_row = self._validate_record(record)
        frame = pd.DataFrame([clean_row], columns=FEATURE_COLUMNS)
        pred_code = int(self.pipeline.predict(frame)[0])
        proba = self.pipeline.predict_proba(frame)[0]
        return self._build_result(clean_row, pred_code, proba)

    def predict_batch(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        """Run vectorized batch inference on a pandas DataFrame of telemetry records."""
        if df.empty:
            return []
        features_df = self._validate_dataframe(df)
        pred_codes = self.pipeline.predict(features_df)
        probas = self.pipeline.predict_proba(features_df)

        results: list[dict[str, Any]] = []
        records = features_df.to_dict(orient="records")
        for row, code, proba in zip(records, pred_codes, probas):
            results.append(self._build_result(row, int(code), proba))
        return results
