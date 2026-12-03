# SentinelNOC — Predictive Data Center & Network Downtime Monitor

**SentinelNOC** is an end-to-end Machine Learning & NOC Command Center platform engineered for **Smart City Surveillance**, **Integrated Command and Control Centers (ICCC)**, and **Mission-Critical Data Center** operations. It predicts impending node degradation and catastrophic outages *before* service interruption occurs—combining multi-factor telemetry classification, composite risk scoring (`0–100`), threshold diagnostics, and actionable engineering remediation playbooks.

---

## Business Impact for Smart City ICCC & NOC Teams

- **Proactive Outage Prevention (`97.08%` Critical Recall):** Catches compound thermal, network congestion, and UPS power failures early to protect continuous CCTV/ANPR feeds and emergency dispatch uptime.
- **Zero-Wait Triage & Automated Remediation:** Translates raw telemetry into plain-English NOC playbooks (CRAC cooling inspection, HSRP/LACP fiber failover prep, VMS RTSP stream rebalancing, and UPS backup checks).
- **Scale-Ready Batch Auditing:** Scores hundreds of edge/core nodes in seconds via CSV upload, ranking `Critical` and `Warning` hosts first for immediate L1/L2 escalation.
- **Lightweight Cloud Deployment:** Ships with a `4.032 MB` compressed `scikit-learn` pipeline—no GPU, PyTorch, or TensorFlow required.

---

## System Architecture

```mermaid
flowchart LR
    A["Smart City & ICCC Telemetry<br/>(CPU, Mem, Temp, BW, Loss, Latency, RTSP Streams, UPS)"] --> B["Scikit-Learn Pipeline<br/>(StandardScaler + ExtraTreesClassifier)"]
    B --> C["DowntimePredictor Engine<br/>(src/predictor.py)"]
    C --> D["Risk Score (0-100) &<br/>Class Probabilities"]
    C --> E["Threshold Rule Audit &<br/>NOC Remediation Playbook"]
    D --> F["SentinelNOC Command Center<br/>(Streamlit + Plotly Dark UI)"]
    E --> F
    F --> G["Live Simulator | Batch CSV Scanner | Model Explainability"]
```

---

## Model Performance (`models/metrics.json`)

Evaluated on a stratified 80/20 split (`9,600` train / `2,400` holdout test rows) across `12,000` synthetic ICCC telemetry records (`55%` Normal, `25%` Warning, `20%` Critical) using 5-fold Stratified Cross-Validation:

| Algorithm | CV Accuracy | CV Macro F1 | CV Critical Recall | Test Accuracy | Test Macro F1 | Test Critical Recall |
|---|---:|---:|---:|---:|---:|---:|
| `RandomForestClassifier` | 0.9599 | 0.9545 | 0.9646 | 0.9579 | 0.9507 | 0.9688 |
| **`ExtraTreesClassifier` (Champion)** | **0.9587** | **0.9553** | **0.9698** | **0.9513** | **0.9461** | **0.9708** |
| `HistGradientBoostingClassifier` | 0.9593 | 0.9538 | 0.9661 | 0.9554 | 0.9482 | 0.9667 |

### Champion Model Summary (`ExtraTreesClassifier`)
- **Test Accuracy:** `95.13%`
- **Macro F1-Score:** `94.61%`
- **Critical-Class Recall:** `97.08%` (`466 / 480` Critical incidents caught; `0` Critical misclassified as Normal)
- **Macro Precision / Recall:** `93.96%` / `95.40%`
- **Artifact Size:** `4.032 MB` (`models/downtime_model.joblib`)
- **Top Predictive Features:** `server_temp_c` (`19.03%`), `cpu_usage_pct` (`17.31%`), `ups_load_pct` (`15.24%`), `active_camera_streams` (`12.63%`), `bandwidth_util_pct` (`12.04%`), `memory_usage_pct` (`11.91%`).

---

## Project Structure

```text
Netpulseai/
├── .streamlit/
│   └── config.toml           # Dark Command Center theme & headless server config
├── data/
│   ├── generate_dataset.py   # 12,000-row ICCC telemetry generator (seed=42)
│   └── telemetry_data.csv    # Pre-generated dataset (0.55 MB)
├── models/
│   ├── downtime_model.joblib # Serialized ExtraTreesClassifier pipeline (4.03 MB)
│   └── metrics.json          # CV comparison, confusion matrix, feature importances
├── src/
│   ├── __init__.py
│   ├── train_model.py        # 5-fold Stratified CV benchmark & model export
│   └── predictor.py          # DowntimePredictor single & batch inference + NOC actions
├── tests/
│   └── test_pipeline.py      # Automated pytest validation suite
├── app.py                    # 3-tab Streamlit + Plotly NOC dashboard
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

4. **Launch the SentinelNOC dashboard:**
   ```bash
   streamlit run app.py
   ```

---

## Deploy to Streamlit Community Cloud

Because `models/downtime_model.joblib` (`4.03 MB`), `models/metrics.json`, and `data/telemetry_data.csv` (`0.55 MB`) are committed directly in the repository, Streamlit Community Cloud boots immediately without retraining:

1. **Push this repository to GitHub** (public or private repo).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** and select:
   - **Repository:** `<your-username>/SentinelNOC` (or your repo name)
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy!** — Streamlit Cloud will install the pinned packages in `requirements.txt`, apply `.streamlit/config.toml`, and launch the live dark-mode NOC dashboard.
