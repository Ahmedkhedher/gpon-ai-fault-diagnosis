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
import Network as net
import otdr

# ── Configuration ─────────────────────────────────────────────────────────────
BROKER        = "broker.emqx.io"
PORT          = 1883
INPUT_TOPIC   = "gpon/ont/+/telemetry"
OUTPUT_TOPIC  = "gpon/ai/diagnostics"

INFLUX_URL    = "http://localhost:8181"
INFLUX_DB     = "gpon"
_DIR          = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH    = os.path.join(_DIR, "gpon_fault_classifier.joblib")
ANOMALY_PATH  = os.path.join(_DIR, "gpon_anomaly_detector.joblib")

SPLITTER_LOSS = {2: 3.5, 4: 7.2, 8: 10.5, 16: 13.8, 32: 17.2, 64: 20.5, 128: 24.0}

FEATURES = [
    "fiber_length_km",
    "splitters_ratio",
    "total_loss_db",
    "rx_power_dbm",
    "optical_margin_db",
    "temperature_c",
    "voltage_v",
    "laser_bias_current_ma",
    "loss_per_km",
    "excess_loss_db",
    "rx_tx_discrepancy_db",
    "bias_temp_ratio",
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
    def __init__(self, model_path: str = MODEL_PATH, anomaly_path: str = ANOMALY_PATH, use_mqtt: bool = True):
        print("=" * 65)
        print("  GPON REAL-TIME AI DIAGNOSTIC & ROOT-CAUSE AGENT")
        print("=" * 65)
        print(f"Loading trained ML ensemble from '{model_path}'...")
        self.model = joblib.load(model_path)
        if hasattr(self.model, "n_jobs"):
            self.model.n_jobs = 1
        if hasattr(self.model, "named_estimators_") and "rf" in self.model.named_estimators_:
            self.model.named_estimators_["rf"].n_jobs = 1
            self.feature_importances = dict(zip(FEATURES, self.model.named_estimators_["rf"].feature_importances_))
        elif hasattr(self.model, "feature_importances_"):
            self.feature_importances = dict(zip(FEATURES, self.model.feature_importances_))
        else:
            self.feature_importances = {f: 1.0 / len(FEATURES) for f in FEATURES}

        self.anomaly_model = joblib.load(anomaly_path) if os.path.exists(anomaly_path) else None
        if self.anomaly_model is not None and hasattr(self.anomaly_model, "n_jobs"):
            self.anomaly_model.n_jobs = 1

        self.classes = list(self.model.classes_)
        self.use_mqtt = use_mqtt
        self._ont_history: dict[str, list[dict]] = {}
        print(f"Model loaded successfully! Supported fault classes: {', '.join(self.classes)}\n")

        self.client = None
        if self.use_mqtt:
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

    def _compute_xai_attributions(self, telemetry: dict, fiber_len: float, split_ratio: int, total_loss: float, rx_power: float, margin: float, temp: float, voltage: float, bias: float, loss_per_km: float) -> list[dict]:
        """Computes human-readable Explainable AI (XAI) feature attributions against ITU-T G.984 baselines."""
        n_conn = int(telemetry.get("number_of_connectors", 2))
        n_splice = int(telemetry.get("number_of_splices", 2))
        baseline_loss = net.total_path_loss(fiber_len, split_ratio, n_conn, n_splice)
        baseline_rx = net.OLT_TX - baseline_loss
        baseline_margin = net.optical_margin(baseline_rx)

        feature_specs = [
            ("total_loss_db", "Total Optical Loss", total_loss, baseline_loss, "dB"),
            ("rx_power_dbm", "Rx Optical Power", rx_power, baseline_rx, "dBm"),
            ("optical_margin_db", "Optical Safety Margin", margin, baseline_margin, "dB"),
            ("laser_bias_current_ma", "Laser Bias Current", bias, 14.0, "mA"),
            ("temperature_c", "Transceiver Temp", temp, 41.5, "°C"),
            ("loss_per_km", "Loss per km", loss_per_km, baseline_loss / max(0.1, fiber_len), "dB/km"),
            ("voltage_v", "Supply Voltage", voltage, 3.30, "V"),
        ]

        attributions = []
        for feat_key, label, val, base, unit in feature_specs:
            delta = val - base
            scale = max(abs(base), 1.0)
            rel_dev = abs(delta) / scale
            imp = float(self.feature_importances.get(feat_key, 0.05))
            impact_score = round(min(100.0, rel_dev * imp * 400.0), 1)
            sign = "+" if delta >= 0 else ""
            attributions.append({
                "feature": feat_key,
                "label": label,
                "value": round(val, 2),
                "baseline": round(base, 2),
                "delta": round(delta, 2),
                "delta_text": f"{sign}{delta:.2f} {unit}",
                "unit": unit,
                "importance_pct": round(imp * 100.0, 1),
                "impact_score": impact_score
            })

        attributions.sort(key=lambda x: x["impact_score"], reverse=True)
        return attributions[:5]

    def _generate_otdr_for_report(self, telemetry: dict, pred_label: str) -> dict:
        """Generates a live OTDR trace and pinpoints physical fault distance."""
        fiber_len = float(telemetry.get("fiber_length_km", 5.0))
        fault_loc = telemetry.get("fault_location_km")
        events = [
            {"type": "splitter", "label": "1:32 Splitter", "location": round(fiber_len * 0.25, 2), "loss": 1.2, "reflection": 0.4},
            {"type": "splice", "label": "Fusion Splice", "location": round(fiber_len * 0.50, 2), "loss": net.loss_per_splice, "reflection": 0.0},
        ]

        effective_len = fiber_len
        end_refl = 2.0
        pinpoint_km = None

        if pred_label == "Fiber_Cut":
            pinpoint_km = float(fault_loc) if fault_loc is not None else round(fiber_len * 0.74, 2)
            effective_len = pinpoint_km
            end_refl = 2.8  # High Fresnel reflection at air-glass break
            events.append({"type": "cut", "label": "FIBER BREAK", "location": pinpoint_km, "loss": 35.0, "reflection": 2.8})
        elif pred_label == "Fiber_Bend":
            pinpoint_km = float(fault_loc) if fault_loc is not None else round(fiber_len * 0.62, 2)
            events.append({"type": "bend", "label": "Macro-Bend", "location": pinpoint_km, "loss": 6.0, "reflection": 0.0})
        elif pred_label == "Dirty_Connector":
            pinpoint_km = float(fault_loc) if fault_loc is not None else round(fiber_len * 0.88, 2)
            events.append({"type": "dirty_connector", "label": "Dirty Connector", "location": pinpoint_km, "loss": 3.8, "reflection": 1.4})

        sampling = max(0.02, round(fiber_len / 180.0, 3))
        distances, powers = otdr.generate_otdr_trace(
            fiber_length=effective_len,
            events=events,
            max_distance=round(fiber_len * 1.12, 2),
            sampling_interval=sampling,
            initial_power=3.0,
            noise_floor=-18.0,
            noise_std=0.06,
            end_reflection=end_refl
        )

        return {
            "distances_km": [round(float(d), 3) for d in distances],
            "powers_dbm": [round(float(p), 2) for p in powers],
            "events": events,
            "pinpoint_km": pinpoint_km,
            "nominal_length_km": fiber_len,
            "auto_triggered": pred_label in ("Fiber_Cut", "Fiber_Bend", "Dirty_Connector")
        }

    def _compute_predictive_health(self, ont_id: str, margin: float, temp: float, bias: float, anomaly_score: float) -> dict:
        """Computes Link Health Index (0-100) and predictive maintenance forecast from rolling history."""
        hist = self._ont_history.setdefault(ont_id, [])
        hist.append({"margin": margin, "temp": temp, "bias": bias})
        if len(hist) > 12:
            hist.pop(0)

        # Health score components (0-100)
        margin_score = max(0.0, min(40.0, (margin / 12.0) * 40.0))
        temp_score = max(0.0, min(25.0, ((75.0 - temp) / 33.0) * 25.0))
        bias_score = max(0.0, min(25.0, ((32.0 - bias) / 18.0) * 25.0))
        anom_penalty = (anomaly_score / 100.0) * 10.0
        health_index = round(max(0.0, min(100.0, margin_score + temp_score + bias_score + (10.0 - anom_penalty))), 1)

        trend = "Stable"
        forecast = "All optical & DDM parameters stable within ITU-T G.984 envelope."
        if len(hist) >= 3:
            margin_slope = (hist[-1]["margin"] - hist[0]["margin"]) / len(hist)
            bias_slope = (hist[-1]["bias"] - hist[0]["bias"]) / len(hist)
            temp_slope = (hist[-1]["temp"] - hist[0]["temp"]) / len(hist)
            if margin <= 0.0:
                trend = "Critical"
                forecast = "Link below -28 dBm receiver sensitivity (LOS). Immediate restoration required."
            elif margin_slope < -0.5 or margin < 3.0:
                trend = "Degrading"
                forecast = f"Optical margin trending down ({margin_slope:+.2f} dB/tick); approaching sensitivity limit."
            elif bias_slope > 0.6 or bias > 24.0:
                trend = "Degrading"
                forecast = f"Laser bias elevated ({bias:.1f} mA); proactive SFP replacement recommended."
            elif temp_slope > 0.8 or temp > 65.0:
                trend = "Degrading"
                forecast = f"Transceiver temperature elevated ({temp:.1f}°C); thermal throttling risk."

        return {
            "health_index": health_index,
            "trend": trend,
            "forecast": forecast,
        }

    def analyze_telemetry(self, telemetry: dict, include_otdr: bool = True) -> dict:
        """Runs Dual-Stage AI (IsolationForest + Soft-Voting Ensemble), XAI, health forecast, and OTDR."""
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

        # Physics-engineered features
        expected_loss = fiber_len * 0.25 + SPLITTER_LOSS.get(split_ratio, 17.2) + 1.0
        excess_loss = total_loss - expected_loss
        rx_tx_discrepancy = (3.0 - total_loss) - rx_power
        bias_temp_ratio = bias / max(1.0, temp)

        feat_df = pd.DataFrame([{
            "fiber_length_km": fiber_len,
            "splitters_ratio": split_ratio,
            "total_loss_db": total_loss,
            "rx_power_dbm": rx_power,
            "optical_margin_db": margin,
            "temperature_c": temp,
            "voltage_v": voltage,
            "laser_bias_current_ma": bias,
            "loss_per_km": loss_per_km,
            "excess_loss_db": excess_loss,
            "rx_tx_discrepancy_db": rx_tx_discrepancy,
            "bias_temp_ratio": bias_temp_ratio,
        }])[FEATURES]

        # Stage 1: Unsupervised Zero-Day Anomaly Detection (IsolationForest)
        anomaly_score_pct = 0.0
        is_anomaly = False
        if self.anomaly_model is not None:
            raw_score = float(self.anomaly_model.decision_function(feat_df)[0])
            # Map decision_function (positive=normal, negative=anomaly) to 0..100% anomaly score
            anomaly_score_pct = round(max(0.0, min(100.0, (0.12 - raw_score) / 0.32 * 100.0)), 1)
            is_anomaly = bool(self.anomaly_model.predict(feat_df)[0] == -1)

        # Stage 2: Supervised Soft-Voting Ensemble + Per-Model Consensus
        pred_label = str(self.model.predict(feat_df)[0])
        probabilities = self.model.predict_proba(feat_df)[0]
        confidence = float(np.max(probabilities)) * 100.0
        prob_map = {
            cls: round(float(prob) * 100.0, 1)
            for cls, prob in sorted(zip(self.classes, probabilities), key=lambda x: x[1], reverse=True)
        }

        model_votes = []
        if hasattr(self.model, "named_estimators_"):
            label_map = {
                "rf": "Random Forest",
                "hgb": "HistGradientBoosting",
                "mlp": "Neural Net (MLP)",
            }
            for key, est in self.model.named_estimators_.items():
                ep = est.predict_proba(feat_df)[0]
                idx = int(np.argmax(ep))
                model_votes.append({
                    "model": label_map.get(key, key),
                    "prediction": str(self.classes[idx]),
                    "confidence_pct": round(float(ep[idx]) * 100.0, 1),
                })

        kb_entry = DIAGNOSTIC_KNOWLEDGE_BASE.get(pred_label, {
            "severity": "UNKNOWN",
            "root_cause": "Unclassified optical anomaly.",
            "recommendation": "Perform full physical layer optical audit."
        })

        explanations = self._compute_xai_attributions(
            telemetry, fiber_len, split_ratio, total_loss, rx_power, margin, temp, voltage, bias, loss_per_km
        )
        health = self._compute_predictive_health(ont_id, margin, temp, bias, anomaly_score_pct)

        report = {
            "ont_id": ont_id,
            "timestamp": round(time.time(), 2),
            "predicted_fault": pred_label,
            "confidence_pct": round(confidence, 1),
            "probabilities": prob_map,
            "model_votes": model_votes,
            "anomaly_score_pct": anomaly_score_pct,
            "is_anomaly": is_anomaly,
            "health": health,
            "severity": kb_entry["severity"],
            "root_cause": kb_entry["root_cause"],
            "recommended_action": kb_entry["recommendation"],
            "explanations": explanations,
            "metrics_snapshot": {
                "rx_power_dbm": rx_power,
                "total_loss_db": total_loss,
                "optical_margin_db": margin,
                "temperature_c": temp,
                "laser_bias_current_ma": bias,
                "voltage_v": voltage
            }
        }

        if include_otdr:
            report["otdr_scan"] = self._generate_otdr_for_report(telemetry, pred_label)

        return report

    def diagnose(self, telemetry: dict):
        report = self.analyze_telemetry(telemetry, include_otdr=False)
        ont_id = report["ont_id"]
        pred_label = report["predicted_fault"]
        confidence = report["confidence_pct"]
        rx_power = report["metrics_snapshot"]["rx_power_dbm"]
        margin = report["metrics_snapshot"]["optical_margin_db"]

        # Publish report to MQTT
        if self.client is not None:
            self.client.publish(OUTPUT_TOPIC, json.dumps(report), qos=1)

        # Write to InfluxDB for Grafana AI feed
        self.write_ai_record_to_influx(report)

        # Color-coded console logging
        severity = report["severity"]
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
            print(f"   ► Root Cause: {report['root_cause']}")
            print(f"   ► Action    : {report['recommended_action']}\n")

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
