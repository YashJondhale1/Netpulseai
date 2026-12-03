"""Inference wrapper and NOC diagnostic advisor for SentinelNOC."""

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

# Engineering thresholds: (warning_threshold, critical_threshold, unit, label, recommendation)
THRESHOLD_RULES: dict[str, tuple[float, float, str, str, str]] = {
    "cpu_usage_pct": (
        75.0,
        88.0,
        "%",
        "CPU Utilization",
        "Throttle non-critical video analytics jobs and rebalance VM/container compute workloads across ICCC cluster nodes.",
    ),
    "memory_usage_pct": (
        78.0,
        90.0,
        "%",
        "Memory Utilization",
        "Inspect VMS buffer caches for memory leaks, clear stale RTSP frame queues, and migrate high-memory services to standby hosts.",
    ),
    "server_temp_c": (
        65.0,
        78.0,
        "°C",
        "Server Rack Temperature",
        "Dispatch facilities team for immediate CRAC cooling inspection, verify cold-aisle airflow/chiller state, and shed thermal load.",
    ),
    "bandwidth_util_pct": (
        78.0,
        88.0,
        "%",
        "Uplink Bandwidth Utilization",
        "Initiate HSRP/LACP fiber failover prep, enforce QoS DSCP prioritization for PTZ/ANPR feeds, and cap secondary mirror traffic.",
    ),
    "packet_loss_pct": (
        1.5,
        3.5,
        "%",
        "Packet Loss",
        "Inspect SFP+ optical transceiver levels and core switch interfaces; trigger HSRP/LACP fiber failover prep to backup ring.",
    ),
    "network_latency_ms": (
        85.0,
        150.0,
        "ms",
        "Network Latency",
        "Audit BGP/OSPF routing convergence and congested aggregation links; reroute ICCC surveillance streams onto low-latency paths.",
    ),
    "active_camera_streams": (
        1750.0,
        2150.0,
        "streams",
        "Active RTSP Camera Streams",
        "Execute VMS camera stream load balancing across secondary NVR recording nodes and temporarily step down non-priority stream bitrates.",
    ),
    "ups_load_pct": (
        75.0,
        88.0,
        "%",
        "UPS Load",
        "Perform immediate UPS backup check, verify generator auto-transfer readiness, and balance PDU phases across redundant power feeds.",
    ),
}


class DowntimePredictor:
    """Loads the trained SentinelNOC pipeline and produces predictions with NOC diagnostics."""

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
    def _evaluate_thresholds(row: Mapping[str, float]) -> tuple[list[str], list[str]]:
        violated: list[str] = []
        recommendations: list[str] = []

        for feature in FEATURE_COLUMNS:
            warn_th, crit_th, unit, label, rec = THRESHOLD_RULES[feature]
            val = float(row[feature])
            if val >= crit_th:
                violated.append(f"{label} ({feature}={val:.2f}{unit} >= Critical {crit_th:g}{unit})")
                recommendations.append(rec)
            elif val >= warn_th:
                violated.append(f"{label} ({feature}={val:.2f}{unit} >= Warning {warn_th:g}{unit})")
                recommendations.append(rec)

        return violated, recommendations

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

        risk_score = float(
            np.clip(
                0.0 * prob_map["Normal"] + 45.0 * prob_map["Warning"] + 100.0 * prob_map["Critical"],
                0.0,
                100.0,
            )
        )

        violated, recommendations = self._evaluate_thresholds(row)
        status_label = STATUS_LABELS[int(pred_code)]

        if not recommendations:
            if status_label == "Normal":
                recommendations = [
                    "All telemetry within nominal operating envelope; continue automated NOC polling."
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
            "status_code": int(pred_code),
            "probabilities": prob_map,
            "risk_score": round(risk_score, 2),
            "violated_thresholds": violated,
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
