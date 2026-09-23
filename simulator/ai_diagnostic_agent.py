"""
ai_diagnostic_agent.py - Real-Time AI Fault Diagnostic & Predictive Maintenance Agent
Consumes live GPON telemetry, runs ML inference, performs Root Cause Analysis (RCA),
and generates prescriptive field recommendations.
"""

import os
import time
import json
import joblib
import numpy as np
import pandas as pd
import requests
import paho.mqtt.client as mqtt

# ── Configuration ─────────────────────────────────────────────────────────────
BROKER        = "broker.emqx.io"
PORT          = 1883
INPUT_TOPIC   = "gpon/ont/+/telemetry"
OUTPUT_TOPIC  = "gpon/ai/diagnostics"

INFLUX_URL    = "http://localhost:8181"
INFLUX_DB     = "gpon"
_DIR          = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH    = os.path.join(_DIR, "gpon_fault_classifier.joblib")

FEATURES = [
    "fiber_length_km",
    "splitters_ratio",
    "total_loss_db",
    "rx_power_dbm",
    "optical_margin_db",
    "temperature_c",
    "voltage_v",
    "laser_bias_current_ma",
    "loss_per_km"
]

# ── Expert Knowledge Base: Root Causes & Prescriptive Recommendations ──────────
DIAGNOSTIC_KNOWLEDGE_BASE = {
    "Healthy": {
        "severity": "NORMAL",
        "root_cause": "All optical loss budget and transceiver DDM parameters within ITU-T G.984 nominal limits.",
        "recommendation": "No technician action required. Continuous monitoring active."
    },
    "Fiber_Bend": {
        "severity": "WARNING",
        "root_cause": "Macrobending attenuation detected along drop fiber. Bend radius likely pinched under 15mm.",
        "recommendation": "Dispatch field technician to inspect drop cable route and relieve tight cable ties/corners."
    },
    "Fiber_Cut": {
        "severity": "CRITICAL",
        "root_cause": "Complete optical blackout (Loss of Signal). Fiber severed between optical splitter and ONT.",
        "recommendation": "Run OTDR trace immediately to pinpoint break distance; dispatch emergency fusion splice crew."
    },
    "Dirty_Connector": {
        "severity": "WARNING",
        "root_cause": "Localized ferrule contamination (dust, oil, or air-gap) causing excess insertion loss.",
        "recommendation": "Clean optical connector endface with one-click cleaner and 99% isopropyl alcohol."
    },
    "Laser_Aging": {
        "severity": "WARNING",
        "root_cause": "Transceiver laser diode degradation. Driver circuit pumping abnormally high bias current (>24 mA).",
        "recommendation": "Schedule proactive ONT SFP transceiver replacement during next routine maintenance window."
    },
    "Thermal_Stress": {
        "severity": "CRITICAL",
        "root_cause": "Optical transceiver temperature exceeds safe operating threshold (>65°C). Thermal runaway risk.",
        "recommendation": "Inspect enclosure ventilation, verify fan operation, and clear any cooling intake obstructions."
    }
}


class AIDiagnosticAgent:
    def __init__(self, model_path: str = MODEL_PATH):
        print("=" * 65)
        print("  GPON REAL-TIME AI DIAGNOSTIC & ROOT-CAUSE AGENT")
        print("=" * 65)
        print(f"Loading trained ML model from '{model_path}'...")
        self.model = joblib.load(model_path)
        self.classes = list(self.model.classes_)
        print(f"Model loaded successfully! Supported fault classes: {', '.join(self.classes)}\n")

        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message

    def start(self):
        print(f"[AI Agent] Connecting to MQTT broker {BROKER}:{PORT}...")
        self.client.connect(BROKER, PORT, keepalive=60)
        self.client.loop_forever()

    def on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            client.subscribe(INPUT_TOPIC)
            print(f"[AI Agent] Online & Listening for live telemetry on: {INPUT_TOPIC}")
            print(f"[AI Agent] Publishing AI diagnostic reports to : {OUTPUT_TOPIC}\n")
        else:
            print(f"[AI Agent] Connection failed: {reason_code}")

    def on_message(self, client, userdata, msg):
        try:
            data = json.loads(msg.payload.decode())
            self.diagnose(data)
        except Exception as e:
            print(f"[AI Agent] Error analyzing message: {e}")

    def diagnose(self, telemetry: dict):
        ont_id = telemetry.get("ont_id", "UNKNOWN")
        fiber_len = float(telemetry.get("fiber_length_km", 5.0))
        split_ratio_raw = str(telemetry.get("splitters_ratio", "1:32"))
        split_ratio = int(split_ratio_raw.split(":")[-1])
        total_loss = float(telemetry.get("total_loss_db", 18.0))
        rx_power = float(telemetry.get("rx_power_dbm", -15.0))
        margin = float(telemetry.get("optical_margin_db", 12.0))
        temp = float(telemetry.get("temperature_c", 42.0))
        voltage = float(telemetry.get("voltage_v", 3.30))
        bias = float(telemetry.get("laser_bias_current_ma", 14.2))
        loss_per_km = total_loss / max(0.1, fiber_len)

        # Build feature vector
        feat_df = pd.DataFrame([{
            "fiber_length_km": fiber_len,
            "splitters_ratio": split_ratio,
            "total_loss_db": total_loss,
            "rx_power_dbm": rx_power,
            "optical_margin_db": margin,
            "temperature_c": temp,
            "voltage_v": voltage,
            "laser_bias_current_ma": bias,
            "loss_per_km": loss_per_km
        }])[FEATURES]

        # ML Inference
        pred_label = self.model.predict(feat_df)[0]
        probabilities = self.model.predict_proba(feat_df)[0]
        confidence = float(np.max(probabilities)) * 100.0

        # Retrieve Knowledge Base RCA & Recommendation
        kb_entry = DIAGNOSTIC_KNOWLEDGE_BASE.get(pred_label, {
            "severity": "UNKNOWN",
            "root_cause": "Unclassified optical anomaly.",
            "recommendation": "Perform full physical layer optical audit."
        })

        # Assemble diagnostic report
        report = {
            "ont_id": ont_id,
            "timestamp": round(time.time(), 2),
            "predicted_fault": pred_label,
            "confidence_pct": round(confidence, 1),
            "severity": kb_entry["severity"],
            "root_cause": kb_entry["root_cause"],
            "recommended_action": kb_entry["recommendation"],
            "metrics_snapshot": {
                "rx_power_dbm": rx_power,
                "total_loss_db": total_loss,
                "optical_margin_db": margin,
                "temperature_c": temp,
                "laser_bias_current_ma": bias
            }
        }

        # Publish report to MQTT
        self.client.publish(OUTPUT_TOPIC, json.dumps(report), qos=1)

        # Write to InfluxDB for Grafana AI feed
        self.write_ai_record_to_influx(report)

        # Color-coded console logging
        severity = kb_entry["severity"]
        if severity == "NORMAL":
            status_icon = "🟢"
        elif severity == "WARNING":
            status_icon = "🟡"
        else:
            status_icon = "🔴"

        print(
            f"{status_icon} [AI-DIAGNOSTIC] {ont_id}: {pred_label} ({confidence:.1f}% confidence) | "
            f"Rx: {rx_power:5.2f} dBm | Margin: {margin:4.1f} dB"
        )
        if pred_label != "Healthy":
            print(f"   ► Root Cause: {kb_entry['root_cause']}")
            print(f"   ► Action    : {kb_entry['recommendation']}\n")

    def write_ai_record_to_influx(self, report: dict):
        """Streams AI diagnostic evaluation into InfluxDB."""
        ont_id = report["ont_id"]
        pred = report["predicted_fault"]
        severity = report["severity"]
        conf = report["confidence_pct"]
        timestamp_ns = int(report["timestamp"] * 1_000_000_000)

        # Escape quotes in strings
        rc = report["root_cause"].replace('"', '\\"')
        action = report["recommended_action"].replace('"', '\\"')

        lp = (
            f"ai_diagnostics,ont_id={ont_id},predicted_fault={pred},severity={severity} "
            f'confidence_pct={conf:.1f},root_cause="{rc}",recommended_action="{action}" '
            f"{timestamp_ns}"
        )
        url = f"{INFLUX_URL}/api/v3/write_lp?db={INFLUX_DB}"
        try:
            requests.post(url, data=lp, timeout=3)
        except Exception:
            pass


if __name__ == "__main__":
    agent = AIDiagnosticAgent()
    agent.start()
