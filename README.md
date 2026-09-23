# 🌐 Autonomous GPON Optical Distribution Network (ODN) Simulator & AI Diagnostic Suite

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![ITU-T G.984](https://img.shields.io/badge/Standard-ITU--T%20G.984-orange.svg)](https://www.itu.int/rec/T-REC-G.984.2/en)
[![MQTT](https://img.shields.io/badge/Messaging-MQTT%20v5%2Fv3.1.1-brightgreen.svg)](https://mqtt.org/)
[![InfluxDB 3](https://img.shields.io/badge/Database-InfluxDB%203%20Core-blueviolet.svg)](https://www.influxdata.com/)
[![Grafana](https://img.shields.io/badge/Visualization-Grafana%20NOC-F46800.svg)](https://grafana.com/)
[![ML Model](https://img.shields.io/badge/AI%20Classifier-Random%20Forest%2093.3%25-red.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An enterprise-grade, physics-accurate GPON Optical Distribution Network (ODN) simulation platform and real-time AI fault diagnostic agent. The system models ITU-T G.984 multi-wavelength optical propagation, SFF-8472 transceiver Digital Diagnostic Monitoring (DDM), orchestrates concurrent multi-ONT customer drop branches, provides an interactive CLI fault injection engine, stores telemetry in InfluxDB 3, visualizes NOC metrics in Grafana, and deploys an autonomous Machine Learning agent for real-time Root Cause Analysis (RCA) and prescriptive field technician guidance.

---

## 🏛️ System Architecture

```
                                 [ITU-T G.984 Physics Engine]
                                               │
                   ┌───────────────────────────┼───────────────────────────┐
                   ▼                           ▼                           ▼
               [ONT_01]                    [ONT_02]                    [ONT_03]
          Residential (5.0 km)        Enterprise (8.5 km)        Rural Edge (14.2 km)
                   │                           │                           │
                   └───────────────────────────┼───────────────────────────┘
                                               │  MQTT (paho-mqtt v2)
                                               ▼  Topic: gpon/ont/+/telemetry
                                ┌─────────────────────────────┐
                                │      EMQX MQTT Broker       │
                                └──────────────┬──────────────┘
                                               │
                       ┌───────────────────────┴───────────────────────┐
                       ▼                                               ▼
            [Telemetry Collector]                           [AI Diagnostic Agent]
            - InfluxDB 3 Line Protocol                     - Random Forest (93.3% Acc)
            - Tagged & Structured Ingestion                - Real-Time Feature Extraction
                       │                                   - RCA & Prescriptive Actions
                       │                                               │
                       ▼                                               ▼
            ┌──────────────────────────────────────────────────────────────┐
            │                  InfluxDB 3 Time-Series                      │
            │           Tables: ont_telemetry & ai_diagnostics             │
            └──────────────────────────────┬───────────────────────────────┘
                                           │  SQL via Infinity Plugin
                                           ▼
            ┌──────────────────────────────────────────────────────────────┐
            │                 Grafana Enterprise NOC Suite                 │
            │   - Optical Power & Loss Graphs   - DDM Diagnostics          │
            │   - Multi-ONT Fleet Status Matrix - AI Confidence Gauge      │
            │   - Live AI Prediction Badge      - Actionable Field Guide   │
            └──────────────────────────────────────────────────────────────┘
```

---

## ✨ Core Features

### 1. ITU-T G.984 Optical Physics Engine
- **Multi-Wavelength Attenuation**:
  - Downstream: $1490\text{ nm} @ 0.25\text{ dB/km}$ (single-mode fiber G.652)
  - Upstream: $1310\text{ nm} @ 0.35\text{ dB/km}$
- **Optical Safety Margin Calculation**:
  $$P_{\text{margin}} = P_{\text{rx}} - P_{\text{sensitivity\_min}}$$
- **Photodiode Detector Measurement Noise**: Realistic RSSI detector jitter ($\sigma = 0.07\text{ dBm}$) avoiding synthetic flat lines.
- **SFF-8472 Transceiver DDM Telemetry**: Operating temperature ($40\text{--}75^\circ\text{C}$), internal supply voltage ($3.3\text{V} \pm 0.05\text{V}$), and laser diode bias current ($12\text{--}35\text{ mA}$).

### 2. Multi-ONT Concurrent Fleet Orchestration
Simulates concurrent customer drop profiles sharing a 1:32 optical splitter tree:
| ONT ID | Profile | Fiber Length | Split Ratio | Connectors / Splices | Baseline Loss |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ONT_01** | Residential Suburban | 5.0 km | 1:32 | 2 / 2 | 19.42 dB |
| **ONT_02** | Business Enterprise | 8.5 km | 1:32 | 2 / 3 | 20.30 dB |
| **ONT_03** | Rural Long-Reach | 14.2 km | 1:32 | 3 / 4 | 21.72 dB |

### 3. Dynamic Remote Fault Injection Engine
Supports targeted branch or broadcast fault injection over MQTT:
- `bend`: Macro-bending insertion loss (+6.0 dB)
- `cut`: Total physical fiber break / Loss of Signal ($P_{\text{rx}} = -55\text{ dBm}$)
- `dirty_connector`: Endface contamination (+3.8 dB loss)
- `laser_aging`: Laser diode degradation (high bias current + TX power drop)
- `thermal_stress`: Transceiver thermal overload ($+28^\circ\text{C}$)
- `restore`: Seamless link restoration to baseline
- `demo`: Automated 60-second end-to-end presentation sequence

### 4. Autonomous AI Diagnostic & RCA Agent
- **Trained Model**: Random Forest Classifier trained on 9,000 synthetic samples.
- **Accuracy**: **93.28% validation accuracy** across 6 distinct fault modes.
- **Root Cause Analysis (RCA)**: Pinpoints specific physical failure modes (e.g., ferrule contamination vs. fiber pinch).
- **Prescriptive Field Recommendations**: Auto-generates exact technician instructions (e.g., *"Clean connector endface with 99% IPA"* or *"Dispatch emergency crew with OTDR"*).

### 5. Enterprise Grafana NOC Dashboard
Unified operations center providing:
- Optical Power Received ($P_{\text{rx}}$) and Safety Margin Gauges
- Path Loss and Received Power Time-Series Trends
- Transceiver DDM telemetry (Temperature, Supply Voltage, Laser Bias Current)
- Fleet Health Status Matrix
- AI Classification Confidence Gauge & Severity Badges
- Real-Time AI Diagnostics Event Feed Table

---

## 📂 Project Structure

```text
├── simulator/
│   ├── Network.py                  # ITU-T G.984 physics, attenuation & DDM models
│   ├── ont_agent.py                # Autonomous ONT agent with DDM & fault engine
│   ├── network_simulator.py        # Multi-ONT concurrent fleet orchestrator
│   ├── fault_injector.py           # CLI & automated fault injection console
│   ├── telemetry_collector.py      # MQTT to InfluxDB 3 time-series pipeline
│   ├── generate_dataset.py         # Synthetic ML dataset generator (9k samples)
│   ├── dataset_gpon_faults.csv     # Labeled optical training dataset
│   ├── train_model.py              # Random Forest training & evaluation pipeline
│   ├── gpon_fault_classifier.joblib# Serialized AI model (93.3% accuracy)
│   ├── model_metadata.json         # Feature importance & performance metadata
│   ├── ai_diagnostic_agent.py      # Real-time AI inference & RCA agent
│   └── otdr.py                     # Synthetic OTDR backscatter trace simulator
├── requirements.txt                # Python project dependencies
├── .gitignore                      # Git ignore rules
└── README.md                       # Documentation
```

---

## 🚀 Quickstart Guide

### 1. Prerequisites
- Python 3.10+
- InfluxDB 3 Core (listening on port `8181`)
- Grafana (listening on port `3000` with Infinity plugin)

### 2. Installation
```powershell
# Clone the repository
git clone https://github.com/Ahmedkhedher/gpon-ai-fault-diagnosis.git
cd gpon-ai-fault-diagnosis

# Install dependencies
pip install -r requirements.txt
```

### 3. Running the Components

**Step 1: Start InfluxDB 3**
```powershell
influxdb3.exe serve --object-store memory --node-id local --without-auth
```

**Step 2: Start Telemetry Ingestion Pipeline**
```powershell
cd simulator
python telemetry_collector.py
```

**Step 3: Start Multi-ONT Network Fleet**
```powershell
cd simulator
python network_simulator.py
```

**Step 4: Start AI Diagnostic Agent**
```powershell
cd simulator
python ai_diagnostic_agent.py
```

**Step 5: Run Automated Demo Scenario**
```powershell
cd simulator
python fault_injector.py --fault demo
```

---

## 📊 Machine Learning Model Performance

| Metric | Value |
| :--- | :--- |
| **Algorithm** | Random Forest Classifier (100 estimators, max depth 12) |
| **Dataset Size** | 9,000 samples (balanced across 6 classes) |
| **Overall Accuracy** | **93.28%** |
| **Input Features** | `fiber_length_km`, `splitters_ratio`, `total_loss_db`, `rx_power_dbm`, `optical_margin_db`, `temperature_c`, `voltage_v`, `laser_bias_current_ma`, `loss_per_km` |

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
