"""
Network.py - GPON Optical Physics, Loss Budget, and Transceiver DDM Model
ITU-T G.984 Compliant Optical Distribution Network (ODN) Simulation
"""

import numpy as np

# ── Optical Line Terminal (OLT) Transmit Parameters (ITU-T G.984.2 Class B+) ──
OLT_TX = 3.0                     # Typical OLT transmit power in dBm (+1.5 to +5.0 dBm)
Receiver_sensitivity_max = -8.0  # Max overload threshold (damage limit: > -8 dBm)
Receiver_sensitivity_min = -28.0 # Minimum receiver sensitivity threshold (-28 dBm)

# ── Optical Fiber Attenuation by Wavelength (SMF-28 Standard) ──────────────────
# Downstream operates at 1490 nm; Upstream operates at 1310 nm
Fiber_attenuation_1490nm = 0.25  # dB/km (Downstream data & voice)
Fiber_attenuation_1310nm = 0.35  # dB/km (Upstream data & voice)
Fiber_attenution_per_km  = Fiber_attenuation_1490nm  # Default downstream

# ── Passive Optical Component Loss Constants (dB) ─────────────────────────────
loss_per_splice    = 0.10        # Typical fusion splice loss (dB)
loss_per_connector = 0.40        # High-grade SC/APC optical connector loss (dB)
reflection_peak    = 0.50        # Fresnel reflection boost peak for OTDR (dB)

# ── Standard Optical Splitter Loss Table (Theoretical + Excess Loss in dB) ────
splitter_loss = {
    "1:2"  : 3.5,
    "1:4"  : 7.2,
    "1:8"  : 10.5,
    "1:16" : 13.8,
    "1:32" : 17.2,
    "1:64" : 20.5,
    "1:128": 24.0,
}


def total_path_loss(
    fiber_length: float,
    splitters_ratio: int | str,
    number_of_connectors: int = 2,
    number_of_splices: int = 2,
    wavelength: str = "1490nm"
) -> float:
    """
    Computes total optical path insertion loss (dB) across the ODN link.
    """
    attenuation_rate = Fiber_attenuation_1310nm if str(wavelength).startswith("1310") else Fiber_attenuation_1490nm
    fiber_loss = fiber_length * attenuation_rate

    ratio_key = f"1:{splitters_ratio}" if not str(splitters_ratio).startswith("1:") else str(splitters_ratio)
    if ratio_key not in splitter_loss:
        raise ValueError(f"Invalid splitter ratio '{splitters_ratio}'. Valid options: {', '.join(splitter_loss.keys())}")

    split_loss = splitter_loss[ratio_key]
    conn_loss = number_of_connectors * loss_per_connector
    splice_loss = number_of_splices * loss_per_splice

    return fiber_loss + split_loss + conn_loss + splice_loss


def received_power(olt_tx: float, total_loss: float, add_noise: bool = False, noise_std: float = 0.08) -> float:
    """
    Calculates received optical power (dBm) at the ONT photo-detector.
    Optionally adds realistic photodiode RSSI measurement jitter (Gaussian noise).
    """
    rx = olt_tx - total_loss
    if add_noise:
        rx += np.random.normal(0.0, noise_std)
    return rx


def optical_margin(rx_power: float) -> float:
    """
    Computes the optical power safety margin (dB) before signal drop.
    Positive value indicates headroom; <= 0 dB indicates service failure.
    """
    return rx_power - Receiver_sensitivity_min


def link_status(rx: float) -> tuple[str, str]:
    """
    Evaluates optical link operational status according to ITU-T G.984 boundaries.
    Returns (status_label, severity_level).
    Severity levels: 'GOOD', 'WARNING', 'CRITICAL'.
    """
    if Receiver_sensitivity_min <= rx < Receiver_sensitivity_max:
        if abs(rx - Receiver_sensitivity_min) <= 2.5:
            return "Marginal Power (Near Sensitivity Limit)", "WARNING"
        elif abs(Receiver_sensitivity_max - rx) <= 2.0:
            return "High Power (Near Receiver Saturation)", "WARNING"
        else:
            return "Good", "GOOD"
    elif rx >= Receiver_sensitivity_max:
        return "Overload (Risk of Photodiode Damage)", "CRITICAL"
    else:
        return "Loss of Signal (Power Below Sensitivity)", "CRITICAL"


def sample_transceiver_ddm(
    rx_power: float,
    temp_baseline: float = 42.0,
    voltage_baseline: float = 3.30,
    bias_baseline: float = 14.5
) -> dict:
    """
    Simulates SFF-8472 Digital Diagnostic Monitoring (DDM) internal telemetry:
    - Temperature (°C) with thermal drift
    - Supply Voltage (V)
    - Laser Bias Current (mA)
    """
    temp = temp_baseline + np.random.normal(0.0, 0.4)
    voltage = voltage_baseline + np.random.normal(0.0, 0.015)
    bias_current = bias_baseline + np.random.normal(0.0, 0.25)

    return {
        "temperature_c": round(float(temp), 2),
        "voltage_v": round(float(voltage), 3),
        "laser_bias_current_ma": round(float(bias_current), 2)
    }


def network_snapshot(onts: list[dict]) -> list[dict]:
    """
    Evaluates optical budget and health for a fleet of ONTs in the GPON network.
    """
    snapshot_results = []
    for ont in onts:
        ont_id = ont.get("id", "Unknown_ONT")
        try:
            fiber_len = ont["fiber_length"]
            split_ratio = ont["splitters_ratio"]
            connectors = ont.get("number_of_connectors", 2)
            splices = ont.get("number_of_splices", 1)

            loss = total_path_loss(fiber_len, split_ratio, connectors, splices)
            rx = received_power(OLT_TX, loss, add_noise=False)
            margin = optical_margin(rx)
            status_text, severity = link_status(rx)
            ddm = sample_transceiver_ddm(rx)

            snapshot_results.append({
                "id": ont_id,
                "fiber_length_km": fiber_len,
                "splitters_ratio": f"1:{split_ratio}",
                "total_loss_db": round(loss, 2),
                "received_power_dbm": round(rx, 2),
                "optical_margin_db": round(margin, 2),
                "link_status": status_text,
                "severity": severity,
                "ddm": ddm,
                "error": None
            })
        except Exception as e:
            snapshot_results.append({
                "id": ont_id,
                "link_status": "Config Error",
                "severity": "CRITICAL",
                "error": str(e)
            })
    return snapshot_results


if __name__ == "__main__":
    sample_onts = [
        {"id": "ONT_01_Residential", "fiber_length": 5.0,  "splitters_ratio": 32, "number_of_connectors": 2, "number_of_splices": 2},
        {"id": "ONT_02_Business",    "fiber_length": 8.5,  "splitters_ratio": 32, "number_of_connectors": 2, "number_of_splices": 1},
        {"id": "ONT_03_RuralEdge",   "fiber_length": 18.0, "splitters_ratio": 64, "number_of_connectors": 3, "number_of_splices": 4},
    ]

    print("=== GPON ITU-T G.984 NETWORK SNAPSHOT ===")
    for res in network_snapshot(sample_onts):
        print(f"\n[{res['id']}] Status: {res['link_status']} ({res['severity']})")
        print(f"  Loss: {res.get('total_loss_db')} dB | Rx: {res.get('received_power_dbm')} dBm | Margin: {res.get('optical_margin_db')} dB")
        if 'ddm' in res:
            d = res['ddm']
            print(f"  DDM: Temp={d['temperature_c']}°C, Vcc={d['voltage_v']}V, Bias={d['laser_bias_current_ma']}mA")
