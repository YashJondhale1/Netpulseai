# NetPulse AI — Predictive Data Center & Network Downtime Monitor

**NetPulse AI** is an end-to-end Machine Learning & Hybrid NOC Command Center platform engineered for **Smart City Surveillance**, **Integrated Command and Control Centers (ICCC)**, and **Mission-Critical Data Center** operations. It predicts impending node degradation and catastrophic outages *before* service interruption occurs—combining single-domain and compound telemetry ML classification, a deterministic **NOC Safety Guardrail**, composite risk scoring (`0–100`), threshold diagnostics, and actionable engineering remediation playbooks.

---

## Business Impact for Smart City ICCC & NOC Teams

- **Proactive Outage Prevention (`98.83%` Critical Recall):** Catches both multi-factor cascades and isolated single-domain failures (fiber packet drops, high network latency, CRAC cooling faults, UPS overloads) to protect continuous CCTV/ANPR feeds and emergency dispatch uptime.
- **Zero-Contradiction Hybrid Decision Engine:** Combines `RandomForestClassifier` predictions with deterministic **NOC Safety Guardrails**, ensuring status banners, Risk Scores, and engineering remediation alerts are always 100% consistent.
- **Zero-Wait Triage & Automated Remediation:** Translates raw telemetry into actionable NOC playbooks (CRAC cooling inspection, HSRP/LACP fiber failover prep, VMS RTSP stream rebalancing, and UPS backup checks).
- **Scale-Ready Batch Auditing:** Scores hundreds of edge/core nodes in seconds via CSV upload, ranking `Critical` and `Warning` hosts first for immediate L1/L2 escalation.
- **Lightweight Cloud Deployment:** Ships with a `1.593 MB` compressed `scikit-learn` pipeline—no GPU, PyTorch, or TensorFlow required.

---

## System Architecture

```mermaid
flowchart LR
    A["Smart City & ICCC Telemetry<br/>(CPU, Mem, Temp, BW, Loss, Latency, RTSP Streams, UPS)"] --> B["Scikit-Learn Pipeline<br/>(StandardScaler + RandomForestClassifier)"]
    B --> C["Hybrid Inference Engine<br/>(DowntimePredictor + NOC Safety Guardrail)"]
    C --> D["Risk Score (0-100) &<br/>Class Probabilities"]
    C --> E["Threshold Rule Audit &<br/>NOC Remediation Playbook"]
    D --> F["NetPulse AI Command Center<br/>(Streamlit + Plotly Dark UI)"]
    E --> F
    F --> G["Live Simulator | Batch CSV Scanner | Model Explainability"]
```

---

## Model Performance (`models/metrics.json`)

Evaluated on a stratified 80/20 split (`9,600` train / `2,400` holdout test rows) across `12,000` synthetic ICCC telemetry records (`52.05%` Normal, `26.56%` Warning, `21.39%` Critical) using 5-fold Stratified Cross-Validation:

| Algorithm | CV Accuracy | CV Macro F1 | CV Critical Recall | Test Accuracy | Test Macro F1 | Test Critical Recall |
|---|---:|---:|---:|---:|---:|---:|
| **`RandomForestClassifier` (Champion)** | **0.9738** | **0.9711** | **0.9805** | **0.9771** | **0.9749** | **0.9883** |
| `ExtraTreesClassifier` | 0.9723 | 0.9700 | 0.9815 | 0.9738 | 0.9719 | 0.9883 |
| `HistGradientBoostingClassifier` | 0.9722 | 0.9691 | 0.9747 | 0.9725 | 0.9689 | 0.9825 |

### Champion Model Summary (`RandomForestClassifier`)
- **Test Accuracy:** `97.71%`
- **Macro F1-Score:** `97.49%`
- **Critical-Class Recall:** `98.83%` (`507 / 513` Critical incidents caught; `0` Critical misclassified as Normal)
- **Macro Precision / Recall:** `97.14%` / `97.87%`
- **Artifact Size:** `1.593 MB` (`models/downtime_model.joblib`)
- **Top Predictive Features:** `network_latency_ms` (`25.24%`), `server_temp_c` (`22.81%`), `packet_loss_pct` (`22.26%`), `ups_load_pct` (`15.22%`), `cpu_usage_pct` (`6.55%`), `memory_usage_pct` (`4.66%`).

---

## Project Structure

```text
Netpulseai/
├── .streamlit/
│   └── config.toml           # Deep obsidian-navy theme & headless server config
├── assets/
│   └── styles.css            # Enterprise glassmorphism, grid & keyframe animations
├── data/
│   ├── generate_dataset.py   # 12,000-row single-domain & compound telemetry generator
│   └── telemetry_data.csv    # Pre-generated dataset (0.55 MB)
├── models/
│   ├── downtime_model.joblib # Serialized RandomForestClassifier pipeline (1.59 MB)
│   └── metrics.json          # CV comparison, confusion matrix, feature importances
├── src/
│   ├── __init__.py
│   ├── train_model.py        # 5-fold Stratified CV benchmark & model export
│   └── predictor.py          # DowntimePredictor + Hybrid NOC Safety Guardrail
├── tests/
│   └── test_pipeline.py      # Automated pytest validation & regression suite
├── app.py                    # 4-tab NetPulse AI Command Center dashboard
├── requirements.txt          # Minimal pinned Linux-compatible runtime dependencies
└── .gitignore
```

---

## Local Setup & Run Commands

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **(Optional) Regenerate data & retrain models:**
   ```bash
   python data/generate_dataset.py
   python src/train_model.py
   ```

3. **Run automated tests (requires `pytest`):**
   ```bash
   pip install pytest
   pytest -v
   ```

4. **Launch the NetPulse AI dashboard:**
   ```bash
   streamlit run app.py
   ```

---

## Deploy to Streamlit Community Cloud

Because `models/downtime_model.joblib` (`1.59 MB`), `models/metrics.json`, and `data/telemetry_data.csv` (`0.55 MB`) are committed directly in the repository, Streamlit Community Cloud boots immediately without retraining:

1. **Push this repository to GitHub** (public or private repo).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** and select:
   - **Repository:** `<your-username>/Netpulseai`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy!** — Streamlit Cloud will install the pinned packages in `requirements.txt`, apply `.streamlit/config.toml`, and launch the live dark-mode **NetPulse AI** dashboard.
