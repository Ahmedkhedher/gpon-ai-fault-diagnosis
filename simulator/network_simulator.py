"""
network_simulator.py - Multi-ONT GPON ODN Fleet Orchestrator
Simulates an entire Optical Distribution Network tree with diverse customer drop profiles.
"""

import time
import threading
from ont_agent import ONT_agent

# ── Realistic GPON Fleet Topologies (ITU-T G.984 ODN Architecture) ────────────
ONT_FLEET_CONFIGS = [
    {
        "ont_id": "ONT_01",
        "name": "Residential Suburban",
        "fiber_length": 5.0,
        "splitters_ratio": 32,
        "number_of_connectors": 2,
        "number_of_splices": 2
    },
    {
        "ont_id": "ONT_02",
        "name": "Business Enterprise",
        "fiber_length": 8.5,
        "splitters_ratio": 32,
        "number_of_connectors": 2,
        "number_of_splices": 3
    },
    {
        "ont_id": "ONT_03",
        "name": "Rural Long-Reach",
        "fiber_length": 14.2,
        "splitters_ratio": 32,
        "number_of_connectors": 3,
        "number_of_splices": 4
    }
]


class GPONNetworkSimulator:
    def __init__(self, fleet_configs: list[dict] | None = None, interval: float = 3.0):
        self.configs = fleet_configs or ONT_FLEET_CONFIGS
        self.interval = interval
        self.agents: list[ONT_agent] = []
        self.threads: list[threading.Thread] = []
        self._running = False

    def start(self):
        """Initializes and runs all simulated ONT agents concurrently."""
        print("=" * 70)
        print("  GPON OPTICAL DISTRIBUTION NETWORK (ODN) MULTI-ONT SIMULATOR")
        print("=" * 70)
        print(f"Deploying {len(self.configs)} ONT Agents on shared GPON OLT port...\n")

        self._running = True

        for cfg in self.configs:
            agent = ONT_agent(
                ont_id=cfg["ont_id"],
                fiber_length=cfg["fiber_length"],
                splitters_ratio=cfg["splitters_ratio"],
                number_of_connectors=cfg.get("number_of_connectors", 2),
                number_of_splices=cfg.get("number_of_splices", 1)
            )
            self.agents.append(agent)

        print("\nAll ONT Agents connected! Starting concurrent telemetry streams...\n")

        for agent in self.agents:
            t = threading.Thread(target=self._run_agent_loop, args=(agent,), daemon=True)
            self.threads.append(t)
            t.start()

        try:
            while self._running:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nShutting down GPON Network Simulator...")
            self.stop()

    def _run_agent_loop(self, agent: ONT_agent):
        while self._running:
            m = agent.publish_telemetry()
            print(
                f"[{m['ont_id']}] Rx: {m['rx_power_dbm']:6.2f} dBm | "
                f"Margin: {m['optical_margin_db']:5.2f} dB | "
                f"Temp: {m['temperature_c']}°C | "
                f"Status: {m['link_status']} | Fault: {m['active_fault']}"
            )
            time.sleep(self.interval)

    def stop(self):
        """Clean shutdown of all agents."""
        self._running = False
        for agent in self.agents:
            try:
                agent.stop()
            except Exception:
                pass
        print("All ONT agents stopped safely.")


if __name__ == "__main__":
    sim = GPONNetworkSimulator(interval=3.0)
    sim.start()
