"""
llama_explainer.py - Local Llama 3.2 Explanation Layer via Ollama
Translates live GPON optical telemetry, Dual-Stage AI ensemble outputs,
XAI feature attributions, and OTDR pinpoints into clear natural-language
explanations and prescriptive field actions.
"""

import os
import json
import time
import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("LLAMA_MODEL", "llama3.2:latest")


class LlamaExplainer:
    """Non-blocking Llama 3.2 explanation generator with graceful offline fallback."""

    def __init__(self, model: str = DEFAULT_MODEL, base_url: str = OLLAMA_URL, timeout: float = 18.0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.cache: dict[str, dict] = {}
        self.in_flight: set[str] = set()

    def _build_prompt(self, ont_id: str, telemetry: dict, ai_report: dict) -> str:
        otdr = ai_report.get("otdr_scan") or {}
        pinpoint = otdr.get("pinpoint_km")
        pinpoint_str = f"{pinpoint:.2f} km" if pinpoint is not None else "N/A (non-localized)"

        xai_top = ", ".join(
            f"{x['label']} ({x['delta_text']})"
            for x in (ai_report.get("explanations") or [])[:3]
        )
        votes = ", ".join(
            f"{v['model']}: {v['prediction']} ({v['confidence_pct']}%)"
            for v in (ai_report.get("model_votes") or [])
        )

        return (
            "You are an expert GPON Optical Network AI Copilot speaking to a NOC engineer during a live demo.\n"
            "Given the live telemetry and ML diagnostic output below, respond ONLY with valid JSON containing exactly 3 keys:\n"
            '{"what_is_happening": "...", "explanation": "...", "recommended_action": "..."}\n'
            "Keep each field concise (1-2 sentences), clear, and specific to the numbers.\n\n"
            f"ONT: {ont_id} (Fiber length: {telemetry.get('fiber_length_km')} km, Splitter: {telemetry.get('splitters_ratio')})\n"
            f"Telemetry: Rx={telemetry.get('rx_power_dbm')} dBm, Total Loss={telemetry.get('total_loss_db')} dB, "
            f"Margin={telemetry.get('optical_margin_db')} dB, Temp={telemetry.get('temperature_c')} C, "
            f"Laser Bias={telemetry.get('laser_bias_current_ma')} mA\n"
            f"AI Ensemble Prediction: {ai_report.get('predicted_fault')} ({ai_report.get('confidence_pct')}% confidence, severity: {ai_report.get('severity')})\n"
            f"Model Votes: {votes}\n"
            f"Zero-Day Anomaly Score (IsolationForest): {ai_report.get('anomaly_score_pct')}%\n"
            f"Top XAI Drivers: {xai_top}\n"
            f"OTDR Pinpoint Distance: {pinpoint_str}\n"
        )

    def _fallback_explanation(self, ont_id: str, telemetry: dict, ai_report: dict, reason: str = "Ollama offline") -> dict:
        pred = ai_report.get("predicted_fault", "Healthy")
        conf = ai_report.get("confidence_pct", 0.0)
        rx = telemetry.get("rx_power_dbm", -15.0)
        margin = telemetry.get("optical_margin_db", 12.0)
        otdr = ai_report.get("otdr_scan") or {}
        pinpoint = otdr.get("pinpoint_km")
        loc_note = f" at {pinpoint:.2f} km" if pinpoint is not None else ""

        if pred == "Healthy":
            what = f"{ont_id} is operating normally with Rx power at {rx:.2f} dBm and {margin:.2f} dB optical margin."
        else:
            what = f"{ont_id} is experiencing {pred.replace('_', ' ')}{loc_note} (AI confidence {conf:.1f}%, Rx {rx:.2f} dBm)."

        return {
            "source": f"Fallback ({reason})",
            "model": self.model,
            "what_is_happening": what,
            "explanation": ai_report.get("root_cause", ""),
            "recommended_action": ai_report.get("recommended_action", ""),
            "timestamp": round(time.time(), 2),
            "pending": False,
        }

    def generate(self, ont_id: str, telemetry: dict, ai_report: dict) -> dict:
        """Synchronously calls local Ollama Llama 3.2 and returns structured explanation."""
        prompt = self._build_prompt(ont_id, telemetry, ai_report)
        try:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0.2, "num_predict": 220},
                },
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                result = self._fallback_explanation(ont_id, telemetry, ai_report, f"HTTP {resp.status_code}")
            else:
                raw_text = resp.json().get("response", "").strip()
                parsed = json.loads(raw_text)
                result = {
                    "source": "Llama 3.2 (Ollama Live)",
                    "model": self.model,
                    "what_is_happening": str(parsed.get("what_is_happening", "")).strip(),
                    "explanation": str(parsed.get("explanation", "")).strip(),
                    "recommended_action": str(parsed.get("recommended_action", "")).strip(),
                    "timestamp": round(time.time(), 2),
                    "pending": False,
                }
        except Exception as exc:
            result = self._fallback_explanation(ont_id, telemetry, ai_report, type(exc).__name__)

        self.cache[ont_id] = {
            "fault": ai_report.get("predicted_fault"),
            "data": result,
        }
        return result

    def get_cached_or_fallback(self, ont_id: str, telemetry: dict, ai_report: dict) -> dict:
        """Returns cached Llama explanation if it matches current fault, else instant fallback."""
        entry = self.cache.get(ont_id)
        cur_fault = ai_report.get("predicted_fault")
        if entry and entry.get("fault") == cur_fault:
            return entry["data"]
        fb = self._fallback_explanation(ont_id, telemetry, ai_report, "Generating..." if ont_id in self.in_flight else "Standby")
        fb["pending"] = ont_id in self.in_flight
        return fb
