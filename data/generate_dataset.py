"""Synthetic telemetry dataset generator for NetPulse AI.

Generates 12,000 realistic rows of Smart City Surveillance & ICCC Data Center
telemetry with physical correlations, single-domain failure regimes (isolated
network, isolated thermal/power, isolated compute/bandwidth saturation),
compound risk logic, and controlled Gaussian sensor noise (3%–4% of feature span).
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

    # Sample operational regimes covering healthy, elevated warning, isolated
    # single-domain failures, and multi-domain cascades.
    regimes = rng.choice(
        [
            "healthy",
            "elevated",
            "isolated_network",
            "isolated_thermal_power",
            "isolated_compute_bw",
            "compound_failure",
        ],
        size=n_rows,
        p=[0.50, 0.22, 0.08, 0.07, 0.07, 0.06],
    )

    streams = np.empty(n_rows, dtype=float)
    cpu = np.empty(n_rows, dtype=float)
    memory = np.empty(n_rows, dtype=float)
    cooling_degradation = np.empty(n_rows, dtype=float)
    bw_extra = np.empty(n_rows, dtype=float)
    link_fault = np.empty(n_rows, dtype=float)
    net_loss_spike = np.zeros(n_rows, dtype=float)
    net_lat_spike = np.zeros(n_rows, dtype=float)
    ups_extra = np.empty(n_rows, dtype=float)

    for i, regime in enumerate(regimes):
        if regime == "healthy":
            streams[i] = rng.uniform(80, 1200)
            cpu[i] = rng.uniform(12, 54)
            memory[i] = rng.uniform(18, 58)
            cooling_degradation[i] = rng.uniform(0.0, 4.0)
            bw_extra[i] = rng.uniform(2.0, 14.0)
            link_fault[i] = rng.uniform(0.0, 0.10)
            ups_extra[i] = rng.uniform(3.0, 14.0)
        elif regime == "elevated":
            streams[i] = rng.uniform(850, 1850)
            cpu[i] = rng.uniform(46, 75)
            memory[i] = rng.uniform(50, 79)
            cooling_degradation[i] = rng.uniform(3.5, 11.5)
            bw_extra[i] = rng.uniform(8.0, 21.0)
            link_fault[i] = rng.uniform(0.15, 0.70)
            net_loss_spike[i] = rng.uniform(0.0, 1.4)
            net_lat_spike[i] = rng.uniform(10.0, 60.0)
            ups_extra[i] = rng.uniform(10.0, 22.0)
        elif regime == "isolated_network":
            # Fiber cut / BGP flap / transceiver fault while compute, thermal, and UPS stay nominal
            streams[i] = rng.uniform(150, 1150)
            cpu[i] = rng.uniform(14, 54)
            memory[i] = rng.uniform(20, 60)
            cooling_degradation[i] = rng.uniform(0.0, 4.5)
            bw_extra[i] = rng.uniform(5.0, 28.0)
            link_fault[i] = rng.uniform(0.8, 2.2)
            net_loss_spike[i] = rng.uniform(2.5, 12.5)
            net_lat_spike[i] = rng.uniform(110.0, 290.0)
            ups_extra[i] = rng.uniform(4.0, 15.0)
        elif regime == "isolated_thermal_power":
            # CRAC chiller fault or UPS overload while network & streams stay moderate
            streams[i] = rng.uniform(250, 1450)
            cpu[i] = rng.uniform(35, 82)
            memory[i] = rng.uniform(30, 72)
            cooling_degradation[i] = rng.uniform(22.0, 46.0)
            bw_extra[i] = rng.uniform(2.0, 15.0)
            link_fault[i] = rng.uniform(0.0, 0.25)
            ups_extra[i] = rng.uniform(32.0, 60.0)
        elif regime == "isolated_compute_bw":
            # High camera stream surge saturating uplink bandwidth and compute/RAM
            streams[i] = rng.uniform(1900, 2490)
            cpu[i] = rng.uniform(72, 97)
            memory[i] = rng.uniform(72, 96)
            cooling_degradation[i] = rng.uniform(4.0, 14.0)
            bw_extra[i] = rng.uniform(22.0, 36.0)
            link_fault[i] = rng.uniform(0.15, 0.85)
            ups_extra[i] = rng.uniform(12.0, 26.0)
        else:  # compound_failure
            streams[i] = rng.uniform(1750, 2500)
            cpu[i] = rng.uniform(78, 99)
            memory[i] = rng.uniform(78, 99)
            cooling_degradation[i] = rng.uniform(14.0, 30.0)
            bw_extra[i] = rng.uniform(16.0, 32.0)
            link_fault[i] = rng.uniform(0.8, 2.4)
            net_loss_spike[i] = rng.uniform(1.5, 6.0)
            net_lat_spike[i] = rng.uniform(40.0, 140.0)
            ups_extra[i] = rng.uniform(20.0, 40.0)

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

    # Packet loss stays low under 85% bandwidth, spikes non-linearly above 85% or during link faults
    bw_excess = np.maximum(0.0, bw_latent - 85.0)
    pkt_loss_latent = np.clip(
        0.08
        + 0.012 * bw_latent
        + 0.055 * (bw_excess ** 1.85)
        + 1.6 * link_fault * (1.0 + 0.08 * bw_excess)
        + net_loss_spike
        + rng.normal(0, 0.15, n_rows),
        0.0,
        15.0,
    )

    # Latency increases with bandwidth saturation, packet loss, and routing/link faults
    latency_latent = np.clip(
        4.0
        + 0.45 * bw_latent
        + 15.0 * pkt_loss_latent
        + 0.40 * (bw_excess ** 1.7)
        + 18.0 * link_fault
        + net_lat_spike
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

    # Compute risk score on true latent state (no leakage into noisy observed telemetry)
    baseline_stress = (
        0.13 * (cpu_latent / 100.0)
        + 0.11 * (mem_latent / 100.0)
        + 0.14 * ((temp_latent - 22.0) / 73.0)
        + 0.12 * (bw_latent / 100.0)
        + 0.17 * (pkt_loss_latent / 15.0)
        + 0.14 * (latency_latent / 350.0)
        + 0.08 * (streams / 2500.0)
        + 0.11 * (ups_latent / 100.0)
    ) * 12.0

    thermal_power_risk = (
        np.maximum(0.0, temp_latent - 62.0) * 1.20
        + np.maximum(0.0, cpu_latent - 76.0) * 0.70
        + np.maximum(0.0, ups_latent - 76.0) * 0.90
        + 0.03 * np.maximum(0.0, temp_latent - 65.0) * np.maximum(0.0, cpu_latent - 70.0)
    )
    network_risk = (
        np.maximum(0.0, bw_latent - 76.0) * 0.85
        + np.maximum(0.0, pkt_loss_latent - 1.5) * 4.50
        + np.maximum(0.0, latency_latent - 80.0) * 0.18
        + 0.05 * np.maximum(0.0, bw_latent - 80.0) * np.maximum(0.0, pkt_loss_latent - 1.5)
    )
    capacity_risk = (
        np.maximum(0.0, mem_latent - 78.0) * 0.75
        + np.maximum(0.0, streams - 1750.0) * 0.020
        + 0.015 * np.maximum(0.0, bw_latent - 88.0) * np.maximum(0.0, streams - 1900.0)
    )

    compound_risk = baseline_stress + thermal_power_risk + network_risk + capacity_risk

    # Single-domain Critical & Warning ground-truth escalation rules on true latent state
    hard_critical = (
        (pkt_loss_latent >= 5.0)
        | (latency_latent >= 180.0)
        | (temp_latent >= 82.0)
        | (cpu_latent >= 94.0)
        | (bw_latent >= 94.0)
        | (ups_latent >= 92.0)
    )
    saturation_warning = (bw_latent >= 90.0) & (streams >= 1950.0)
    network_warning = (pkt_loss_latent >= 2.0) | (latency_latent >= 100.0)

    # Target ~55% Normal (0), ~25% Warning (1), ~20% Critical (2)
    non_hard_mask = ~hard_critical
    q_warn = float(np.quantile(compound_risk[non_hard_mask], 0.66))
    q_crit = float(np.quantile(compound_risk, 0.87))

    status = np.zeros(n_rows, dtype=int)
    status[(compound_risk >= q_warn) | saturation_warning | network_warning] = 1
    status[(compound_risk >= q_crit) | hard_critical] = 2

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
    return pd.DataFrame(data)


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
