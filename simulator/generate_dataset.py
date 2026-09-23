"""
generate_dataset.py - GPON Telemetry & Optical Anomaly Dataset Generator
Generates a realistic, physics-grounded synthetic training dataset of optical and DDM metrics
covering 6 distinct operational and fault states with sensor noise and operational variance.
"""

import numpy as np
import pandas as pd
import Network as net

RANDOM_SEED = 42
SAMPLES_PER_CLASS = 1500  # Total: 6 classes * 1500 = 9,000 samples

CLASSES = [
    "Healthy",
    "Fiber_Bend",
    "Fiber_Cut",
    "Dirty_Connector",
    "Laser_Aging",
    "Thermal_Stress"
]


def generate_gpon_dataset(samples_per_class: int = SAMPLES_PER_CLASS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    np.random.seed(seed)
    records = []

    for label in CLASSES:
        for _ in range(samples_per_class):
            # ── 1. Randomized ODN Physical Topology ───────────────────────────
            fiber_length = np.random.uniform(1.0, 20.0)
            split_ratio = np.random.choice([16, 32, 64], p=[0.2, 0.6, 0.2])
            connectors = np.random.choice([2, 3, 4], p=[0.6, 0.3, 0.1])
            splices = int(np.random.poisson(lam=fiber_length / 4.0)) + 1

            # Baseline optical path loss
            baseline_loss = net.total_path_loss(
                fiber_length=fiber_length,
                splitters_ratio=split_ratio,
                number_of_connectors=connectors,
                number_of_splices=splices
            )

            # Baseline OLT TX and Transceiver DDM values
            tx_power = net.OLT_TX + np.random.normal(0.0, 0.15)
            temp = 41.5 + np.random.normal(0.0, 1.2)
            voltage = 3.30 + np.random.normal(0.0, 0.015)
            bias_current = 14.2 + np.random.normal(0.0, 0.6)

            # ── 2. Fault Model Modulation ─────────────────────────────────────
            fault_loss = 0.0

            if label == "Healthy":
                # Healthy baseline with natural measurement noise
                pass

            elif label == "Fiber_Bend":
                # Macro-bend introduces localized loss (3.0 dB to 12.0 dB)
                fault_loss = np.random.uniform(3.0, 12.0)

            elif label == "Fiber_Cut":
                # Complete physical severance: laser cannot reach photodetector
                fault_loss = 60.0
                rx_power = -55.0 + np.random.normal(0.0, 0.8)
                total_loss = 65.0 + np.random.normal(0.0, 1.0)
                margin = rx_power - net.Receiver_sensitivity_min
                records.append({
                    "fiber_length_km": round(float(fiber_length), 2),
                    "splitters_ratio": int(split_ratio),
                    "total_loss_db": round(float(total_loss), 2),
                    "rx_power_dbm": round(float(rx_power), 2),
                    "optical_margin_db": round(float(margin), 2),
                    "temperature_c": round(float(temp), 2),
                    "voltage_v": round(float(voltage), 3),
                    "laser_bias_current_ma": round(float(bias_current), 2),
                    "loss_per_km": round(float(total_loss / fiber_length), 3),
                    "fault_label": label
                })
                continue

            elif label == "Dirty_Connector":
                # Air gap, dust, or oil contamination on fiber ferrule
                fault_loss = np.random.uniform(2.5, 6.0)
                # Adds higher measurement variance due to speckle/scattering
                tx_power += np.random.normal(0.0, 0.2)

            elif label == "Laser_Aging":
                # Transceiver laser diode degradation:
                # Driver circuit pumps significantly higher bias current to maintain optical output
                bias_current += np.random.uniform(10.0, 22.0)
                tx_power -= np.random.uniform(2.5, 6.0)  # Power droop
                temp += np.random.uniform(2.0, 5.0)     # Extra heat dissipation

            elif label == "Thermal_Stress":
                # Cooling system failure or outdoor enclosure overheating
                temp = np.random.uniform(68.0, 85.0)
                fault_loss = np.random.uniform(1.0, 2.5)  # Thermal expansion loss
                voltage -= np.random.uniform(0.05, 0.12)  # Supply sag
                bias_current += np.random.uniform(3.0, 7.0)

            # Compute optical values for non-cut states with Gaussian detector jitter
            total_loss = baseline_loss + fault_loss
            rx_power = net.received_power(tx_power, total_loss, add_noise=True, noise_std=0.08)
            margin = net.optical_margin(rx_power)

            records.append({
                "fiber_length_km": round(float(fiber_length), 2),
                "splitters_ratio": int(split_ratio),
                "total_loss_db": round(float(total_loss), 2),
                "rx_power_dbm": round(float(rx_power), 2),
                "optical_margin_db": round(float(margin), 2),
                "temperature_c": round(float(temp), 2),
                "voltage_v": round(float(voltage), 3),
                "laser_bias_current_ma": round(float(bias_current), 2),
                "loss_per_km": round(float(total_loss / fiber_length), 3),
                "fault_label": label
            })

    df = pd.DataFrame(records)
    # Shuffle dataset
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


if __name__ == "__main__":
    print("Generating GPON synthetic telemetry dataset...")
    df = generate_gpon_dataset(samples_per_class=SAMPLES_PER_CLASS)
    out_file = "dataset_gpon_faults.csv"
    df.to_csv(out_file, index=False)
    print(f"Dataset generated successfully: {len(df)} samples across {df['fault_label'].nunique()} classes.")
    print(f"Saved to: {out_file}\n")
    print("Class distribution:")
    print(df["fault_label"].value_counts())
    print("\nFeature preview:")
    print(df.head(5))
