"""Synthetic telemetry dataset generator for SentinelNOC.

Generates 12,000 realistic rows of Smart City Surveillance & ICCC Data Center
telemetry with physical correlations, non-linear congestion spikes, compound
risk logic, and controlled Gaussian sensor noise (3%–4% of feature span).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


RANDOM_SEED = 42
NUM_ROWS = 12_000

FEATURE_COLUMNS = [
    "cpu_usage_pct",
    "memory_usage_pct",
    "server_temp_c",
    "bandwidth_util_pct",
    "packet_loss_pct",
    "network_latency_ms",
    "active_camera_streams",
    "ups_load_pct",
]

FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "cpu_usage_pct": (10.0, 100.0),
    "memory_usage_pct": (15.0, 100.0),
    "server_temp_c": (22.0, 95.0),
    "bandwidth_util_pct": (5.0, 100.0),
    "packet_loss_pct": (0.0, 15.0),
    "network_latency_ms": (1.0, 350.0),
    "active_camera_streams": (50.0, 2500.0),
    "ups_load_pct": (15.0, 100.0),
}


def generate_telemetry_dataset(
    n_rows: int = NUM_ROWS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate realistic ICCC data center & surveillance network telemetry."""
    rng = np.random.default_rng(seed)

    # Sample latent operational regimes to yield ~55% Normal, ~25% Warning, ~20% Critical
    # while keeping rich overlap and compound failure patterns across regimes.
    regimes = rng.choice(
        ["healthy", "elevated", "thermal_stress", "network_congestion", "compound_failure"],
        size=n_rows,
        p=[0.50, 0.23, 0.09, 0.09, 0.09],
    )

    streams = np.empty(n_rows, dtype=float)
    cpu = np.empty(n_rows, dtype=float)
    memory = np.empty(n_rows, dtype=float)
    cooling_degradation = np.empty(n_rows, dtype=float)
    bw_extra = np.empty(n_rows, dtype=float)
    link_fault = np.empty(n_rows, dtype=float)
    ups_extra = np.empty(n_rows, dtype=float)

    for i, regime in enumerate(regimes):
        if regime == "healthy":
            streams[i] = rng.uniform(80, 1250)
            cpu[i] = rng.uniform(14, 58)
            memory[i] = rng.uniform(20, 62)
            cooling_degradation[i] = rng.uniform(0.0, 4.0)
            bw_extra[i] = rng.uniform(2.0, 14.0)
            link_fault[i] = rng.uniform(0.0, 0.12)
            ups_extra[i] = rng.uniform(4.0, 15.0)
        elif regime == "elevated":
            streams[i] = rng.uniform(900, 1950)
            cpu[i] = rng.uniform(50, 78)
            memory[i] = rng.uniform(52, 82)
            cooling_degradation[i] = rng.uniform(3.0, 11.0)
            bw_extra[i] = rng.uniform(8.0, 22.0)
            link_fault[i] = rng.uniform(0.05, 0.45)
            ups_extra[i] = rng.uniform(10.0, 24.0)
        elif regime == "thermal_stress":
            streams[i] = rng.uniform(1100, 2350)
            cpu[i] = rng.uniform(70, 97)
            memory[i] = rng.uniform(62, 92)
            cooling_degradation[i] = rng.uniform(14.0, 28.0)
            bw_extra[i] = rng.uniform(5.0, 20.0)
            link_fault[i] = rng.uniform(0.05, 0.5)
            ups_extra[i] = rng.uniform(15.0, 32.0)
        elif regime == "network_congestion":
            streams[i] = rng.uniform(1550, 2480)
            cpu[i] = rng.uniform(55, 86)
            memory[i] = rng.uniform(55, 88)
            cooling_degradation[i] = rng.uniform(2.0, 10.0)
            bw_extra[i] = rng.uniform(16.0, 35.0)
            link_fault[i] = rng.uniform(0.4, 1.5)
            ups_extra[i] = rng.uniform(10.0, 25.0)
        else:  # compound_failure
            streams[i] = rng.uniform(1750, 2500)
            cpu[i] = rng.uniform(78, 99)
            memory[i] = rng.uniform(78, 99)
            cooling_degradation[i] = rng.uniform(12.0, 27.0)
            bw_extra[i] = rng.uniform(14.0, 32.0)
            link_fault[i] = rng.uniform(0.6, 1.8)
            ups_extra[i] = rng.uniform(18.0, 36.0)

    # Derive physically correlated latent metrics before sensor noise
    stream_ratio = streams / 2500.0
    cpu_latent = np.clip(0.65 * cpu + 35.0 * stream_ratio + rng.normal(0, 2.5, n_rows), 10.0, 100.0)
    mem_latent = np.clip(0.68 * memory + 28.0 * stream_ratio + rng.normal(0, 2.5, n_rows), 15.0, 100.0)

    # Server temp correlates with CPU load and CRAC cooling degradation
    temp_latent = np.clip(
        24.0 + 0.44 * cpu_latent + cooling_degradation + rng.normal(0, 1.5, n_rows),
        22.0,
        95.0,
    )

    # Bandwidth correlates strongly with active RTSP camera streams + background traffic
    bw_latent = np.clip(
        6.0 + 68.0 * stream_ratio + bw_extra + rng.normal(0, 2.2, n_rows),
        5.0,
        100.0,
    )

    # Packet loss stays low under 85% bandwidth, spikes non-linearly above 85%
    bw_excess = np.maximum(0.0, bw_latent - 85.0)
    pkt_loss_latent = np.clip(
        0.08
        + 0.012 * bw_latent
        + 0.055 * (bw_excess ** 1.85)
        + 1.6 * link_fault * (1.0 + 0.08 * bw_excess)
        + rng.normal(0, 0.15, n_rows),
        0.0,
        15.0,
    )

    # Latency increases with bandwidth saturation and packet loss
    latency_latent = np.clip(
        4.0
        + 0.45 * bw_latent
        + 15.0 * pkt_loss_latent
        + 0.40 * (bw_excess ** 1.7)
        + 18.0 * link_fault
        + rng.normal(0, 4.0, n_rows),
        1.0,
        350.0,
    )

    # UPS load reflects compute + cooling + power stress
    ups_latent = np.clip(
        14.0 + 0.46 * cpu_latent + 0.22 * mem_latent + 0.55 * ups_extra + rng.normal(0, 2.0, n_rows),
        15.0,
        100.0,
    )

    # Compute compound risk score on true latent state (no data leakage into noisy observed features).
    # A continuous baseline stress index prevents zero-inflation ties while compound terms
    # capture non-linear multi-factor failures (thermal+CPU, congestion+loss+latency, UPS+thermal).
    baseline_stress = (
        0.16 * (cpu_latent / 100.0)
        + 0.14 * (mem_latent / 100.0)
        + 0.16 * ((temp_latent - 22.0) / 73.0)
        + 0.14 * (bw_latent / 100.0)
        + 0.12 * (pkt_loss_latent / 15.0)
        + 0.10 * (latency_latent / 350.0)
        + 0.08 * (streams / 2500.0)
        + 0.10 * (ups_latent / 100.0)
    ) * 12.0

    thermal_risk = (
        np.maximum(0.0, temp_latent - 58.0) * 1.35
        + np.maximum(0.0, cpu_latent - 72.0) * 0.70
        + 0.035 * np.maximum(0.0, temp_latent - 62.0) * np.maximum(0.0, cpu_latent - 68.0)
    )
    network_risk = (
        np.maximum(0.0, bw_latent - 72.0) * 0.85
        + np.maximum(0.0, pkt_loss_latent - 1.2) * 4.8
        + np.maximum(0.0, latency_latent - 75.0) * 0.18
        + 0.06 * np.maximum(0.0, bw_latent - 78.0) * np.maximum(0.0, pkt_loss_latent - 1.2)
    )
    capacity_risk = (
        np.maximum(0.0, mem_latent - 75.0) * 0.80
        + np.maximum(0.0, streams - 1650.0) * 0.022
        + np.maximum(0.0, ups_latent - 74.0) * 0.95
        + 0.03 * np.maximum(0.0, ups_latent - 75.0) * np.maximum(0.0, temp_latent - 62.0)
    )

    compound_risk = baseline_stress + thermal_risk + network_risk + capacity_risk

    # Calibrate thresholds via quantiles to hit ~55% Normal (0), ~25% Warning (1), ~20% Critical (2)
    q_warn = float(np.quantile(compound_risk, 0.55))
    q_crit = float(np.quantile(compound_risk, 0.80))

    status = np.zeros(n_rows, dtype=int)
    status[(compound_risk >= q_warn) & (compound_risk < q_crit)] = 1
    status[compound_risk >= q_crit] = 2

    # Apply controlled Gaussian sensor noise (3.5% of each feature's physical range)
    # to observed telemetry after determining ground-truth operational state.
    noise_fraction = 0.035
    observed = {
        "cpu_usage_pct": cpu_latent,
        "memory_usage_pct": mem_latent,
        "server_temp_c": temp_latent,
        "bandwidth_util_pct": bw_latent,
        "packet_loss_pct": pkt_loss_latent,
        "network_latency_ms": latency_latent,
        "active_camera_streams": streams,
        "ups_load_pct": ups_latent,
    }

    data: dict[str, np.ndarray] = {}
    for col in FEATURE_COLUMNS:
        low, high = FEATURE_BOUNDS[col]
        span = high - low
        noisy = observed[col] + rng.normal(0.0, noise_fraction * span, size=n_rows)
        clipped = np.clip(noisy, low, high)
        if col == "active_camera_streams":
            data[col] = np.round(clipped).astype(int)
        else:
            data[col] = np.round(clipped, 2)

    data["status"] = status
    df = pd.DataFrame(data)
    return df


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    output_path = project_root / "data" / "telemetry_data.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_telemetry_dataset(n_rows=NUM_ROWS, seed=RANDOM_SEED)
    df.to_csv(output_path, index=False)

    counts = df["status"].value_counts().sort_index()
    pcts = (counts / len(df) * 100.0).round(2)
    print(f"Generated {len(df)} rows -> {output_path}")
    print("Class distribution:")
    labels = {0: "Normal", 1: "Warning", 2: "Critical"}
    for cls_id, count in counts.items():
        print(f"  status={cls_id} ({labels[cls_id]}): {count} ({pcts[cls_id]}%)")


if __name__ == "__main__":
    main()
