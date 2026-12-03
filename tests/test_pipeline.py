"""Automated pytest suite for NetPulse AI data, training, and hybrid inference pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import time

import pandas as pd
import pytest

from src.predictor import DowntimePredictor, FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "telemetry_data.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "downtime_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"


@pytest.fixture(scope="module")
def predictor() -> DowntimePredictor:
    return DowntimePredictor()


def test_dataset_shape_and_integrity() -> None:
    """(a) Dataset has 12,000 rows, expected schema, and zero NaNs."""
    assert DATA_PATH.exists(), f"Missing dataset at {DATA_PATH}"
    df = pd.read_csv(DATA_PATH)

    assert len(df) == 12_000
    assert list(df.columns) == [*FEATURE_COLUMNS, "status"]
    assert int(df.isna().sum().sum()) == 0
    assert set(df["status"].unique()) == {0, 1, 2}


def test_model_metrics_and_artifact_size() -> None:
    """(b) Winning model achieves test accuracy >= 0.94, Critical recall >= 0.94, and size < 15 MB."""
    assert MODEL_PATH.exists(), f"Missing model artifact at {MODEL_PATH}"
    assert METRICS_PATH.exists(), f"Missing metrics file at {METRICS_PATH}"

    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    assert size_mb < 15.0, f"Model artifact exceeds 15 MB: {size_mb:.2f} MB"

    with METRICS_PATH.open("r", encoding="utf-8") as fh:
        metrics = json.load(fh)

    assert metrics["accuracy"] >= 0.94, f"Accuracy too low: {metrics['accuracy']}"
    assert metrics["critical_recall"] >= 0.94, f"Critical recall too low: {metrics['critical_recall']}"
    assert "macro_f1" in metrics
    assert "confusion_matrix" in metrics
    assert "feature_importances" in metrics
    assert len(metrics["model_comparison"]) == 3


def test_single_prediction_latency_and_probabilities(predictor: DowntimePredictor) -> None:
    """(c) Single prediction executes in under 100 ms and probabilities sum to 1.0."""
    sample = {
        "cpu_usage_pct": 62.0,
        "memory_usage_pct": 66.0,
        "server_temp_c": 57.0,
        "bandwidth_util_pct": 68.0,
        "packet_loss_pct": 0.9,
        "network_latency_ms": 48.0,
        "active_camera_streams": 1350,
        "ups_load_pct": 60.0,
    }

    # Warm up once to avoid one-time import/JIT overhead skewing per-call latency
    _ = predictor.predict(sample)

    start = time.perf_counter()
    result = predictor.predict(sample)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert elapsed_ms < 100.0, f"Single prediction took {elapsed_ms:.2f} ms (>= 100 ms)"
    assert result["predicted_status"] in {"Normal", "Warning", "Critical"}
    assert 0.0 <= result["risk_score"] <= 100.0

    prob_sum = sum(result["probabilities"].values())
    assert prob_sum == pytest.approx(1.0, abs=1e-6)


def test_extreme_failure_predicts_critical(predictor: DowntimePredictor) -> None:
    """(d) Extreme failure telemetry predicts Critical with actionable NOC diagnostics."""
    critical_sample = {
        "cpu_usage_pct": 96.5,
        "memory_usage_pct": 94.0,
        "server_temp_c": 89.0,
        "bandwidth_util_pct": 97.5,
        "packet_loss_pct": 11.2,
        "network_latency_ms": 295.0,
        "active_camera_streams": 2420,
        "ups_load_pct": 93.0,
    }

    result = predictor.predict(critical_sample)
    assert result["predicted_status"] == "Critical"
    assert result["status_code"] == 2
    assert result["risk_score"] >= 82.0
    assert result["decision_source"] == "Hybrid ML + NOC Safety Guardrail"
    assert len(result["violated_thresholds"]) >= 4
    assert len(result["recommendations"]) >= 1


def test_isolated_network_failure_regression(predictor: DowntimePredictor) -> None:
    """Regression: isolated severe network degradation with normal CPU/Temp MUST predict Critical."""
    isolated_net_sample = {
        "cpu_usage_pct": 35.0,
        "memory_usage_pct": 50.0,
        "server_temp_c": 45.0,
        "bandwidth_util_pct": 45.0,
        "packet_loss_pct": 11.0,
        "network_latency_ms": 270.0,
        "active_camera_streams": 300,
        "ups_load_pct": 50.0,
    }

    raw_frame = pd.DataFrame([isolated_net_sample], columns=FEATURE_COLUMNS)
    assert int(predictor.pipeline.predict(raw_frame)[0]) == 2

    result = predictor.predict(isolated_net_sample)
    assert result["predicted_status"] == "Critical"
    assert result["status_code"] == 2
    assert result["risk_score"] >= 82.0
    assert result["decision_source"] == "Hybrid ML + NOC Safety Guardrail"
    assert any("packet_loss_pct" in v for v in result["violated_thresholds"])
    assert any("network_latency_ms" in v for v in result["violated_thresholds"])


def test_hybrid_guardrail_warning_consistency(predictor: DowntimePredictor) -> None:
    """Verify Warning threshold breach never leaves final status as Normal."""
    isolated_warn_sample = {
        "cpu_usage_pct": 79.0,
        "memory_usage_pct": 40.0,
        "server_temp_c": 45.0,
        "bandwidth_util_pct": 35.0,
        "packet_loss_pct": 0.2,
        "network_latency_ms": 20.0,
        "active_camera_streams": 450,
        "ups_load_pct": 40.0,
    }

    result = predictor.predict(isolated_warn_sample)
    assert result["predicted_status"] in {"Warning", "Critical"}
    assert result["status_code"] >= 1
    assert result["risk_score"] >= 50.0
    assert len(result["violated_thresholds"]) >= 1


def test_healthy_inputs_predict_normal(predictor: DowntimePredictor) -> None:
    """(e) Healthy baseline telemetry predicts Normal with low risk score."""
    healthy_sample = {
        "cpu_usage_pct": 24.0,
        "memory_usage_pct": 32.0,
        "server_temp_c": 35.0,
        "bandwidth_util_pct": 26.0,
        "packet_loss_pct": 0.1,
        "network_latency_ms": 12.0,
        "active_camera_streams": 380,
        "ups_load_pct": 28.0,
    }

    result = predictor.predict(healthy_sample)
    assert result["predicted_status"] == "Normal"
    assert result["status_code"] == 0
    assert result["risk_score"] <= 20.0
    assert result["violated_thresholds"] == []


def test_batch_dataframe_inference_and_validation(predictor: DowntimePredictor) -> None:
    """Verify batch DataFrame inference and missing-feature validation."""
    df = pd.DataFrame(
        [
            {
                "cpu_usage_pct": 22.0,
                "memory_usage_pct": 30.0,
                "server_temp_c": 34.0,
                "bandwidth_util_pct": 20.0,
                "packet_loss_pct": 0.05,
                "network_latency_ms": 10.0,
                "active_camera_streams": 300,
                "ups_load_pct": 26.0,
            },
            {
                "cpu_usage_pct": 95.0,
                "memory_usage_pct": 93.0,
                "server_temp_c": 88.0,
                "bandwidth_util_pct": 96.0,
                "packet_loss_pct": 10.5,
                "network_latency_ms": 280.0,
                "active_camera_streams": 2380,
                "ups_load_pct": 91.0,
            },
        ]
    )

    batch_results = predictor.predict(df)
    assert isinstance(batch_results, list)
    assert len(batch_results) == 2
    assert batch_results[0]["predicted_status"] == "Normal"
    assert batch_results[1]["predicted_status"] == "Critical"

    with pytest.raises(ValueError, match="Missing required telemetry"):
        predictor.predict({"cpu_usage_pct": 50.0})
