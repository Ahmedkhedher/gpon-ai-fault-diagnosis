"""
fault_injector.py - Interactive CLI & Automated Fault Injection Engine
Injects optical distribution network faults into specific ONTs or entire GPON branches via MQTT.
"""

import sys
import time
import json
import argparse
import paho.mqtt.publish as publish

BROKER = "broker.emqx.io"
PORT = 1883


def send_fault_command(target: str, command: str, **kwargs):
    """Publishes a fault injection command payload via MQTT."""
    payload = {"target": target, "command": command, **kwargs}

    if target.upper() == "ALL":
        topic = "gpon/broadcast/command"
    else:
        topic = f"gpon/ont/{target}/command"

    print(f"\n[Fault Injector] Sending command '{command}' to target '{target}' on topic '{topic}'...")
    publish.single(
        topic,
        payload=json.dumps(payload),
        hostname=BROKER,
        port=PORT,
        qos=1
    )
    print(f"[Fault Injector] Successfully delivered: {payload}\n")


def run_automated_demo_scenario():
    """Runs a scripted 60-second real-world GPON fault and recovery sequence."""
    print("\n" + "=" * 65)
    print("  STARTING AUTOMATED GPON FAULT & DIAGNOSTICS DEMO SCENARIO")
    print("=" * 65)

    steps = [
        ("Step 1: Baseline health check", "ALL", "restore", {}, 10),
        ("Step 2: Microbend on ONT_01 drop fiber (+6.0 dB)", "ONT_01", "bend", {"loss": 6.0}, 15),
        ("Step 3: Connector contamination on ONT_02 (+3.5 dB)", "ONT_02", "dirty_connector", {"loss": 3.5}, 12),
        ("Step 4: Severe fiber cut on ONT_03 (Blackout)", "ONT_03", "cut", {}, 15),
        ("Step 5: Network technician repair (Restoring all ONTs)", "ALL", "restore", {}, 5),
    ]

    for title, target, cmd, params, duration in steps:
        print(f"\n>>> {title}")
        send_fault_command(target, cmd, **params)
        print(f"Observing network response on Grafana for {duration} seconds...")
        for remaining in range(duration, 0, -1):
            sys.stdout.write(f"\rNext event in: {remaining:2d}s...")
            sys.stdout.flush()
            time.sleep(1)
        print()

    print("\n[Demo] Scenario complete! All links restored to baseline healthy status.\n")


def interactive_menu():
    """Interactive command-line menu for manual testing."""
    while True:
        print("\n" + "=" * 50)
        print("  GPON FAULT INJECTOR CONTROL CONSOLE")
        print("=" * 50)
        print("Target Options:")
        print("  1. ONT_01 (Residential)")
        print("  2. ONT_02 (Business)")
        print("  3. ONT_03 (Rural Edge)")
        print("  4. ALL (Broadcast / Feeder Fiber)")
        print("  5. Run Automated Demo Scenario (Full Sequence)")
        print("  0. Exit")

        choice = input("\nSelect target [0-5]: ").strip()
        if choice == "0":
            break
        elif choice == "5":
            run_automated_demo_scenario()
            continue

        target_map = {"1": "ONT_01", "2": "ONT_02", "3": "ONT_03", "4": "ALL"}
        target = target_map.get(choice)
        if not target:
            print("Invalid selection.")
            continue

        print(f"\nFault Actions for {target}:")
        print("  1. Inject Fiber Bend (+6.0 dB loss)")
        print("  2. Inject Fiber Cut (Loss of Signal)")
        print("  3. Inject Dirty / Degraded Connector (+3.5 dB)")
        print("  4. Inject Laser Diode Aging (High Bias Current)")
        print("  5. Inject Thermal Stress (+25°C Transceiver Heat)")
        print("  6. Restore to Healthy Baseline")

        action = input("Select action [1-6]: ").strip()
        if action == "1":
            loss_input = input("Enter extra loss in dB [default: 6.0]: ").strip() or "6.0"
            send_fault_command(target, "bend", loss=float(loss_input))
        elif action == "2":
            send_fault_command(target, "cut")
        elif action == "3":
            send_fault_command(target, "dirty_connector", loss=3.8)
        elif action == "4":
            send_fault_command(target, "laser_aging", bias_delta=14.0, tx_drop=3.5)
        elif action == "5":
            send_fault_command(target, "thermal_stress", temp_delta=28.0)
        elif action == "6":
            send_fault_command(target, "restore")
        else:
            print("Invalid action.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPON Fault Injector CLI")
    parser.add_argument("--ont", type=str, help="Target ONT ID (ONT_01, ONT_02, ONT_03, or ALL)")
    parser.add_argument("--fault", type=str, choices=["bend", "cut", "dirty", "aging", "thermal", "restore", "demo"], help="Fault type")
    parser.add_argument("--loss", type=float, default=6.0, help="Loss value in dB for bend/dirty faults")

    args = parser.parse_args()

    if args.fault == "demo":
        run_automated_demo_scenario()
    elif args.ont and args.fault:
        send_fault_command(args.ont, args.fault, loss=args.loss)
    else:
        interactive_menu()
