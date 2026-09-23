"""
telemetry_collector.py - GPON ODN Telemetry Collector & InfluxDB 3 Ingestion Pipeline
Subscribes to MQTT telemetry feeds across all ONTs and streams records into InfluxDB 3.
"""

import json
import time
import requests
import paho.mqtt.client as mqtt

# ── InfluxDB 3 Configuration ──────────────────────────────────────────────────
INFLUX_URL    = "http://localhost:8181"
INFLUX_DB     = "gpon"           # InfluxDB database name

# ── MQTT Broker Configuration ─────────────────────────────────────────────────
BROKER        = "broker.emqx.io"
PORT          = 1883
TOPIC         = "gpon/ont/+/telemetry"  # Wildcard: captures all ONTs


def to_line_protocol(data: dict) -> str:
    """
    Transforms telemetry payload into InfluxDB Line Protocol format:
      measurement[,tag_set] field_set [timestamp]
    """
    ont_id = data.get("ont_id", "ONT_UNKNOWN")
    severity = data.get("severity", "GOOD")
    timestamp_ns = int(data.get("timestamp", time.time()) * 1_000_000_000)

    # Tags: Indexed dimensions for filtering and grouping
    tags = f"ont_id={ont_id},severity={severity}"

    # Escape quotes in string fields
    link_status = str(data.get("link_status", "Good")).replace('"', '\\"')
    active_fault = str(data.get("active_fault", "None")).replace('"', '\\"')

    # Fields: Numeric measurements and string attributes
    fields = [
        f"rx_power={float(data.get('rx_power_dbm', -15.0)):.2f}",
        f"total_loss={float(data.get('total_loss_db', 18.0)):.2f}",
        f"optical_margin={float(data.get('optical_margin_db', 12.0)):.2f}",
        f"fiber_length={float(data.get('fiber_length_km', 5.0)):.2f}",
        f"temperature_c={float(data.get('temperature_c', 42.0)):.2f}",
        f"voltage_v={float(data.get('voltage_v', 3.30)):.3f}",
        f"laser_bias_current_ma={float(data.get('laser_bias_current_ma', 14.5)):.2f}",
        f'link_status="{link_status}"',
        f'active_fault="{active_fault}"'
    ]

    field_str = ",".join(fields)
    return f"ont_telemetry,{tags} {field_str} {timestamp_ns}"


def write_to_influx(line_protocol: str):
    """Posts line protocol payload to InfluxDB 3 write endpoint."""
    url = f"{INFLUX_URL}/api/v3/write_lp?db={INFLUX_DB}"
    try:
        resp = requests.post(url, data=line_protocol, timeout=5)
        if resp.status_code not in (200, 204):
            print(f"[InfluxDB] Write rejected ({resp.status_code}): {resp.text}")
    except requests.exceptions.RequestException as e:
        print(f"[InfluxDB] Connection error: {e}")


def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        client.subscribe(TOPIC)
        print(f"[Collector] Connected to MQTT broker. Listening on: {TOPIC}")
    else:
        print(f"[Collector] MQTT Connection failed: {reason_code}")


def on_message(client, userdata, msg):
    """Processes incoming MQTT telemetry messages."""
    try:
        data = json.loads(msg.payload.decode())
        line = to_line_protocol(data)
        write_to_influx(line)
        print(
            f"[Collector] Stored [{data.get('ont_id')}] "
            f"Rx: {data.get('rx_power_dbm')} dBm | "
            f"Margin: {data.get('optical_margin_db')} dB | "
            f"Fault: {data.get('active_fault')}"
        )
    except Exception as e:
        print(f"[Collector] Ingestion error: {e}")


def main():
    print("=" * 65)
    print("  GPON TELEMETRY INGESTION SERVICE (INFLUXDB 3)")
    print("=" * 65)
    print(f"MQTT Broker : {BROKER}:{PORT}")
    print(f"Topic Stream: {TOPIC}")
    print(f"Target DB   : {INFLUX_URL} (Database: {INFLUX_DB})\n")

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_message = on_message

    client.connect(BROKER, PORT, keepalive=60)
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        print("\n[Collector] Stopped by user.")


if __name__ == "__main__":
    main()
