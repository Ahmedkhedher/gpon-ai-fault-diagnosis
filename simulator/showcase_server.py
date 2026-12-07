"""
showcase_server.py - Self-Contained AI Showcase Web Server & Real-Time Telemetry Bus
Orchestrates the multi-ONT GPON fleet, Random Forest AI diagnostic agent,
Explainable AI (XAI) attribution, live OTDR trace generation, and WebSocket streaming.
"""

import os
import sys
import json
import time
import asyncio
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from ont_agent import ONT_agent
from network_simulator import ONT_FLEET_CONFIGS
from ai_diagnostic_agent import AIDiagnosticAgent
from llama_explainer import LlamaExplainer

STATIC_DIR = os.path.join(_DIR, "static")
METADATA_PATH = os.path.join(_DIR, "model_metadata.json")

DEMO_STEPS = [
    {
        "step": 1,
        "title": "Healthy ODN Baseline",
        "narration": "All 3 ONT branches operating within ITU-T G.984 Class B+ limits. Random Forest confirms 100% nominal health.",
        "target": "ALL",
        "command": "restore",
        "params": {},
        "duration": 6,
    },
    {
        "step": 2,
        "title": "Macro-Bend on Residential Drop (ONT_01)",
        "narration": "Injecting +8.5 dB macro-bend at 3.10 km. AI detects drop in Rx power & margin, auto-triggering an OTDR scan.",
        "target": "ONT_01",
        "command": "bend",
        "params": {"loss": 8.5, "location_km": 3.10},
        "duration": 8,
    },
    {
        "step": 3,
        "title": "Ferrule Contamination on Business Link (ONT_02)",
        "narration": "Dirty SC/APC connector (+3.8 dB) at 7.48 km. AI distinguishes localized connector loss from a macro-bend.",
        "target": "ONT_02",
        "command": "dirty_connector",
        "params": {"loss": 3.8, "location_km": 7.48},
        "duration": 8,
    },
    {
        "step": 4,
        "title": "Critical Fiber Cut on Rural Edge (ONT_03)",
        "narration": "Physical fiber sever at 10.50 km! Rx plunges to -55 dBm. AI flags CRITICAL LOS & pinpoints break for splice crew.",
        "target": "ONT_03",
        "command": "cut",
        "params": {"location_km": 10.50},
        "duration": 9,
    },
    {
        "step": 5,
        "title": "Transceiver Laser Aging (ONT_01)",
        "narration": "DDM telemetry reveals laser bias current spiking (+14 mA) with TX drop. AI predicts proactive SFP replacement.",
        "target": "ONT_01",
        "command": "laser_aging",
        "params": {"bias_delta": 14.0, "tx_drop": 3.5},
        "duration": 8,
    },
    {
        "step": 6,
        "title": "Enclosure Thermal Stress (ONT_02)",
        "narration": "SFF-8472 temperature surges +32°C above baseline. AI classifies Thermal Stress and alerts cooling inspection.",
        "target": "ONT_02",
        "command": "thermal_stress",
        "params": {"temp_delta": 32.0},
        "duration": 7,
    },
    {
        "step": 7,
        "title": "Automated Network Restoration",
        "narration": "Field crews & automated healing clear all faults. Optical budgets and AI confidence return to healthy baseline.",
        "target": "ALL",
        "command": "restore",
        "params": {},
        "duration": 5,
    },
]


class FaultRequest(BaseModel):
    target: str = "ONT_01"
    command: str = "restore"
    loss: float | None = None
    location_km: float | None = None
    bias_delta: float | None = None
    tx_drop: float | None = None
    temp_delta: float | None = None


class ShowcaseEngine:
    """In-process simulation, AI inference, and WebSocket broadcast coordinator."""

    def __init__(self, tick_interval: float = 1.2):
        self.tick_interval = tick_interval
        self.agents: dict[str, ONT_agent] = {}
        self.fleet_meta: dict[str, dict] = {}
        self.ai_agent = AIDiagnosticAgent(use_mqtt=False)
        self.llama = LlamaExplainer()
        self.model_metadata: dict[str, Any] = {}
        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                self.model_metadata = json.load(f)

        for cfg in ONT_FLEET_CONFIGS:
            ont_id = cfg["ont_id"]
            self.fleet_meta[ont_id] = cfg
            self.agents[ont_id] = ONT_agent(
                ont_id=ont_id,
                fiber_length=cfg["fiber_length"],
                splitters_ratio=cfg["splitters_ratio"],
                number_of_connectors=cfg.get("number_of_connectors", 2),
                number_of_splices=cfg.get("number_of_splices", 1),
                use_mqtt=False,
            )

        self.latest_snapshot: dict[str, Any] = {}
        self.event_log: list[dict[str, Any]] = []
        self.last_fault_by_ont: dict[str, str] = {k: "Healthy" for k in self.agents}
        self.clients: set[WebSocket] = set()
        self._running = False
        self._sim_task: asyncio.Task | None = None
        self._demo_task: asyncio.Task | None = None
        self.demo_state: dict[str, Any] = {
            "active": False,
            "step": 0,
            "total_steps": len(DEMO_STEPS),
            "title": "",
            "narration": "",
            "remaining_s": 0,
        }
        self._add_event("SYSTEM", "INFO", "AI Showcase Engine initialized (Offline High-Speed Mode).")

    def _add_event(self, source: str, level: str, message: str):
        self.event_log.insert(0, {
            "time": time.strftime("%H:%M:%S"),
            "source": source,
            "level": level,
            "message": message,
        })
        self.event_log = self.event_log[:40]

    def apply_fault(self, target: str, command: str, **kwargs):
        payload = {"target": target, "command": command}
        for k, v in kwargs.items():
            if v is not None:
                payload[k] = v

        targets = list(self.agents.keys()) if target.upper() == "ALL" else [target]
        for tid in targets:
            if tid in self.agents:
                self.agents[tid].apply_command(payload)

        if command == "restore":
            self._add_event(target, "NORMAL", f"Restored baseline optical health on {target}.")
        else:
            self._add_event(target, "WARNING", f"Injected '{command}' on {target}.")

    def _schedule_llama(self, ont_id: str):
        try:
            loop = asyncio.get_running_loop()
            if ont_id not in self.llama.in_flight:
                loop.create_task(self.trigger_llama(ont_id))
        except RuntimeError:
            pass

    async def trigger_llama(self, ont_id: str) -> dict | None:
        if ont_id not in self.agents:
            return None
        snap_ont = (self.latest_snapshot.get("onts") or {}).get(ont_id)
        if not snap_ont:
            return None
        telemetry = snap_ont["telemetry"]
        ai_report = snap_ont["ai_report"]
        self.llama.in_flight.add(ont_id)
        try:
            res = await asyncio.to_thread(self.llama.generate, ont_id, telemetry, ai_report)
            self._add_event("LLAMA", "INFO", f"Llama 3.2 generated explanation for {ont_id} ({res['source']}).")
            await self.broadcast(self.step_once())
            return res
        finally:
            self.llama.in_flight.discard(ont_id)

    def step_once(self) -> dict[str, Any]:
        onts_payload = {}
        for ont_id, agent in self.agents.items():
            telemetry = agent.get_metrics()
            report = self.ai_agent.analyze_telemetry(telemetry, include_otdr=True)
            pred = report["predicted_fault"]

            if pred != self.last_fault_by_ont.get(ont_id):
                lvl = report["severity"]
                self._add_event(
                    ont_id,
                    lvl,
                    f"AI classified {pred} ({report['confidence_pct']}% conf) on {ont_id}."
                )
                self.last_fault_by_ont[ont_id] = pred
                self._schedule_llama(ont_id)

            llama_exp = self.llama.get_cached_or_fallback(ont_id, telemetry, report)

            onts_payload[ont_id] = {
                "profile": self.fleet_meta[ont_id],
                "telemetry": telemetry,
                "ai_report": report,
                "llama_explanation": llama_exp,
            }

        snapshot = {
            "type": "tick",
            "timestamp": round(time.time(), 2),
            "onts": onts_payload,
            "demo": self.demo_state,
            "events": self.event_log[:18],
        }
        self.latest_snapshot = snapshot
        return snapshot

    async def broadcast(self, message: dict[str, Any]):
        if not self.clients:
            return
        dead: list[WebSocket] = []
        raw = json.dumps(message)
        for ws in list(self.clients):
            try:
                await ws.send_text(raw)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    async def sim_loop(self):
        self._running = True
        while self._running:
            snapshot = self.step_once()
            await self.broadcast(snapshot)
            await asyncio.sleep(self.tick_interval)

    async def start_demo(self):
        if self._demo_task and not self._demo_task.done():
            self._demo_task.cancel()
            try:
                await self._demo_task
            except asyncio.CancelledError:
                pass
        self._demo_task = asyncio.create_task(self._run_demo_sequence())

    async def stop_demo(self):
        if self._demo_task and not self._demo_task.done():
            self._demo_task.cancel()
            try:
                await self._demo_task
            except asyncio.CancelledError:
                pass
        self.demo_state = {
            "active": False,
            "step": 0,
            "total_steps": len(DEMO_STEPS),
            "title": "",
            "narration": "",
            "remaining_s": 0,
        }
        self.apply_fault("ALL", "restore")
        snapshot = self.step_once()
        await self.broadcast(snapshot)

    async def _run_demo_sequence(self):
        try:
            self._add_event("DEMO", "INFO", "Started automated 50s Keynote Showcase Demo.")
            for step_cfg in DEMO_STEPS:
                self.demo_state = {
                    "active": True,
                    "step": step_cfg["step"],
                    "total_steps": len(DEMO_STEPS),
                    "title": step_cfg["title"],
                    "narration": step_cfg["narration"],
                    "remaining_s": step_cfg["duration"],
                }
                self.apply_fault(
                    step_cfg["target"],
                    step_cfg["command"],
                    **step_cfg["params"],
                )
                for rem in range(step_cfg["duration"], 0, -1):
                    self.demo_state["remaining_s"] = rem
                    await asyncio.sleep(1.0)

            self.demo_state = {
                "active": False,
                "step": len(DEMO_STEPS),
                "total_steps": len(DEMO_STEPS),
                "title": "Demo Complete",
                "narration": "All faults diagnosed and resolved. Ready for live Q&A.",
                "remaining_s": 0,
            }
            self._add_event("DEMO", "NORMAL", "Keynote Showcase Demo completed successfully.")
        except asyncio.CancelledError:
            raise


engine = ShowcaseEngine(tick_interval=1.2)


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.step_once()
    engine._sim_task = asyncio.create_task(engine.sim_loop())
    yield
    engine._running = False
    if engine._demo_task and not engine._demo_task.done():
        engine._demo_task.cancel()
    if engine._sim_task:
        engine._sim_task.cancel()


app = FastAPI(title="GPON AI Fault Diagnosis Showcase", lifespan=lifespan)

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def serve_index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/presentation")
async def serve_presentation():
    return FileResponse(os.path.join(os.path.dirname(_DIR), "presentation.html"))


@app.get("/api/state")
async def get_state():
    return JSONResponse({
        "model_metadata": engine.model_metadata,
        "snapshot": engine.latest_snapshot or engine.step_once(),
    })


@app.post("/api/fault")
async def inject_fault(req: FaultRequest):
    engine.apply_fault(
        req.target,
        req.command,
        loss=req.loss,
        location_km=req.location_km,
        bias_delta=req.bias_delta,
        tx_drop=req.tx_drop,
        temp_delta=req.temp_delta,
    )
    snapshot = engine.step_once()
    await engine.broadcast(snapshot)
    return JSONResponse({"status": "ok", "snapshot": snapshot})


@app.post("/api/explain/{ont_id}")
async def api_explain_ont(ont_id: str):
    res = await engine.trigger_llama(ont_id)
    if res is None:
        return JSONResponse({"status": "not_found"}, status_code=404)
    return JSONResponse({"status": "ok", "explanation": res})


@app.post("/api/demo/start")
async def api_start_demo():
    await engine.start_demo()
    return JSONResponse({"status": "started"})


@app.post("/api/demo/stop")
async def api_stop_demo():
    await engine.stop_demo()
    return JSONResponse({"status": "stopped"})


@app.websocket("/ws/live")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    engine.clients.add(websocket)
    try:
        if engine.latest_snapshot:
            await websocket.send_text(json.dumps(engine.latest_snapshot))
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        engine.clients.discard(websocket)
    except Exception:
        engine.clients.discard(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
