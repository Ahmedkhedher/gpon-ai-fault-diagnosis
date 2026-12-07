"""
ont_agent.py - Autonomous GPON ONT Agent with DDM Telemetry & Remote Fault Engine
Simulates realistic optical transceiver behavior, measurement jitter, and multiple fault modes.
"""

import time
import json
import numpy as np
import paho.mqtt.client as mqtt
import Network as net


class ONT_agent:
    def __init__(
        self,
        ont_id: str,
        fiber_length: float,
        splitters_ratio: int = 32,
        number_of_connectors: int = 2,
        number_of_splices: int = 1,
        broker: str = "broker.emqx.io",
        port: int = 1883,
        use_mqtt: bool = True
    ):
        self.ont_id = ont_id
        self.fiber_length = fiber_length
        self.splitters_ratio = splitters_ratio
        self.number_of_connectors = number_of_connectors
        self.number_of_splices = number_of_splices

        self.broker = broker
        self.port = port
        self.use_mqtt = use_mqtt
        self.telemetry_topic = f"gpon/ont/{ont_id}/telemetry"
        self.command_topic = f"gpon/ont/{ont_id}/command"
        self.broadcast_topic = "gpon/broadcast/command"

        # ── Fault State Engine ────────────────────────────────────────────────
        self.fault_loss = 0.0           # Additional optical loss in dB
        self.is_cut = False             # Complete fiber break flag
        self.active_fault = "None"      # Human-readable fault label
        self.fault_type = "Healthy"     # Canonical fault type key
        self.fault_location_km = None   # Physical distance of fault (km)
        self.laser_bias_delta = 0.0     # Laser aging bias current offset (mA)
        self.temp_delta = 0.0           # Thermal stress offset (°C)
        self.olt_tx_offset = 0.0        # OLT TX power degradation offset (dB)

        # ── MQTT Client Setup (Paho v2) ───────────────────────────────────────
        self.client = None
        if self.use_mqtt:
            self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            self.client.on_connect = self.on_connect
            self.client.on_message = self.on_message

            print(f"[{self.ont_id}] Connecting to MQTT broker {self.broker}:{self.port}...")
            self.client.connect(self.broker, self.port, keepalive=60)
            self.client.loop_start()

    def on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            print(f"[{self.ont_id}] Connected to MQTT broker!")
            # Subscribe to dedicated ONT command topic and network-wide broadcast topic
            self.client.subscribe([(self.command_topic, 1), (self.broadcast_topic, 1)])
            print(f"[{self.ont_id}] Subscribed to commands: {self.command_topic} & {self.broadcast_topic}")
        else:
            print(f"[{self.ont_id}] MQTT Connection failed: code {reason_code}")

    def on_message(self, client, userdata, msg):
        """Processes remote fault injection commands."""
        try:
            payload = json.loads(msg.payload.decode())
            self.apply_command(payload)
        except Exception as e:
            print(f"[{self.ont_id}] Failed to parse command message: {e}")

    def apply_command(self, payload: dict):
        """Applies a fault injection or restore command directly to this ONT."""
        target = payload.get("target", self.ont_id)

        # Ignore command if targeted at another specific ONT
        if target not in (self.ont_id, "ALL", "all"):
            return

        cmd = payload.get("command", "").lower()

        if cmd == "bend":
            loss_added = float(payload.get("loss", 6.0))
            self.fault_loss = loss_added
            self.is_cut = False
            self.laser_bias_delta = 0.0
            self.temp_delta = 0.0
            self.olt_tx_offset = 0.0
            self.fault_type = "Fiber_Bend"
            self.fault_location_km = float(payload.get("location_km", round(self.fiber_length * 0.62, 2)))
            self.active_fault = f"Fiber bend (+{loss_added:.1f} dB)"
            print(f"\n>>> [{self.ont_id}] [FAULT] Macro-bend applied (+{loss_added:.1f} dB loss @ {self.fault_location_km} km)\n")

        elif cmd == "cut":
            self.is_cut = True
            self.fault_loss = 0.0
            self.laser_bias_delta = 0.0
            self.temp_delta = 0.0
            self.olt_tx_offset = 0.0
            self.fault_type = "Fiber_Cut"
            self.fault_location_km = float(payload.get("location_km", round(self.fiber_length * 0.74, 2)))
            self.active_fault = "Fiber cut (total loss)"
            print(f"\n>>> [{self.ont_id}] [FAULT] Physical fiber cut! Blackout @ {self.fault_location_km} km.\n")

        elif cmd in ("dirty_connector", "dirty"):
            dirt_loss = float(payload.get("loss", 3.8))
            self.fault_loss = dirt_loss
            self.is_cut = False
            self.laser_bias_delta = 0.0
            self.temp_delta = 0.0
            self.olt_tx_offset = 0.0
            self.fault_type = "Dirty_Connector"
            self.fault_location_km = float(payload.get("location_km", round(self.fiber_length * 0.88, 2)))
            self.active_fault = f"Dirty connector (+{dirt_loss:.1f} dB)"
            print(f"\n>>> [{self.ont_id}] [FAULT] Connector contamination (+{dirt_loss:.1f} dB loss @ {self.fault_location_km} km)\n")

        elif cmd in ("laser_aging", "aging"):
            self.laser_bias_delta = float(payload.get("bias_delta", 12.0))
            self.olt_tx_offset = -float(payload.get("tx_drop", 3.0))
            self.fault_loss = 0.0
            self.temp_delta = 0.0
            self.is_cut = False
            self.fault_type = "Laser_Aging"
            self.fault_location_km = None
            self.active_fault = "Laser aging (high bias current)"
            print(f"\n>>> [{self.ont_id}] [FAULT] Laser diode degradation injected\n")

        elif cmd in ("thermal_stress", "thermal"):
            self.temp_delta = float(payload.get("temp_delta", 28.0))
            self.fault_loss = 1.2
            self.laser_bias_delta = 0.0
            self.olt_tx_offset = 0.0
            self.is_cut = False
            self.fault_type = "Thermal_Stress"
            self.fault_location_km = None
            self.active_fault = "Transceiver thermal stress"
            print(f"\n>>> [{self.ont_id}] [FAULT] High temperature thermal stress (+{self.temp_delta}°C)\n")

        elif cmd == "restore":
            self.fault_loss = 0.0
            self.is_cut = False
            self.laser_bias_delta = 0.0
            self.temp_delta = 0.0
            self.olt_tx_offset = 0.0
            self.fault_type = "Healthy"
            self.fault_location_km = None
            self.active_fault = "None"
            print(f"\n>>> [{self.ont_id}] [RESTORED] Baseline optical health restored.\n")

        else:
            print(f"[{self.ont_id}] Unrecognized command: '{cmd}'")

    def get_metrics(self) -> dict:
        """Computes live telemetry with realistic optical noise and SFF-8472 DDM."""
        if self.is_cut:
            total_loss = 65.0
            rx = -55.0 + np.random.normal(0, 0.5)
            status_text = "Loss of Signal (Fiber Cut)"
            severity = "CRITICAL"
            margin = -27.0
        else:
            baseline_loss = net.total_path_loss(
                self.fiber_length,
                self.splitters_ratio,
                self.number_of_connectors,
                self.number_of_splices
            )
            total_loss = baseline_loss + self.fault_loss
            tx_power = net.OLT_TX + self.olt_tx_offset
            # Add realistic RSSI detector jitter (sigma = 0.07 dBm)
            rx = net.received_power(tx_power, total_loss, add_noise=True, noise_std=0.07)
            margin = net.optical_margin(rx)
            status_text, severity = net.link_status(rx)

        # Transceiver DDM Telemetry
        ddm = net.sample_transceiver_ddm(
            rx,
            temp_baseline=41.5 + self.temp_delta,
            voltage_baseline=3.30,
            bias_baseline=14.0 + self.laser_bias_delta
        )

        telemetry = {
            "ont_id": self.ont_id,
            "timestamp": round(time.time(), 2),
            "fiber_length_km": self.fiber_length,
            "splitters_ratio": f"1:{self.splitters_ratio}",
            "total_loss_db": round(float(total_loss), 2),
            "rx_power_dbm": round(float(rx), 2),
            "optical_margin_db": round(float(margin), 2),
            "temperature_c": ddm["temperature_c"],
            "voltage_v": ddm["voltage_v"],
            "laser_bias_current_ma": ddm["laser_bias_current_ma"],
            "link_status": status_text,
            "severity": severity,
            "active_fault": self.active_fault,
            "fault_location_km": self.fault_location_km,
            "number_of_connectors": self.number_of_connectors,
            "number_of_splices": self.number_of_splices
        }
        return telemetry

    def publish_telemetry(self) -> dict:
        """Generates and publishes telemetry heartbeat over MQTT (if enabled)."""
        metrics = self.get_metrics()
        if self.client is not None:
            payload = json.dumps(metrics)
            self.client.publish(self.telemetry_topic, payload, qos=1)
        return metrics

    def run(self, interval: float = 3.0, max_iterations: int | None = None):
        """Main execution loop publishing telemetry periodically."""
        print(f"[{self.ont_id}] Telemetry loop started (interval: {interval}s). Press Ctrl+C to stop.\n")
        iterations = 0
        try:
            while max_iterations is None or iterations < max_iterations:
                m = self.publish_telemetry()
                print(
                    f"[{self.ont_id}] Rx: {m['rx_power_dbm']:6.2f} dBm | "
                    f"Loss: {m['total_loss_db']:5.2f} dB | "
                    f"Margin: {m['optical_margin_db']:5.2f} dB | "
                    f"Temp: {m['temperature_c']}°C | "
                    f"Status: {m['link_status']} | Fault: {m['active_fault']}"
                )
                iterations += 1
                time.sleep(interval)
        except KeyboardInterrupt:
            print(f"\n[{self.ont_id}] Interrupted by user.")
        finally:
            self.stop()

    def stop(self):
        """Disconnects cleanly from the MQTT broker."""
        if self.client is not None:
            self.client.loop_stop()
            self.client.disconnect()
            print(f"[{self.ont_id}] Disconnected.")


if __name__ == "__main__":
    agent = ONT_agent(
        ont_id="ONT_01",
        fiber_length=5.0,
        splitters_ratio=32,
        number_of_connectors=2,
        number_of_splices=1
    )
    agent.run(interval=3.0)