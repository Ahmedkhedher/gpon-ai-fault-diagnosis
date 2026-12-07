"""
run_showcase.py - One-Click Launcher for the GPON AI Showcase Command Center
Starts the FastAPI + WebSocket server and opens the live dashboard in your browser.
"""

import os
import sys
import time
import socket
import shutil
import subprocess
import threading
import webbrowser
import uvicorn

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SIM_DIR = os.path.join(ROOT_DIR, "simulator")
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.6)
        return s.connect_ex((host, port)) == 0


def _ensure_ollama_running():
    if _is_port_open("127.0.0.1", 11434):
        print("  Ollama LLM    : Online (127.0.0.1:11434)")
        return
    ollama_bin = shutil.which("ollama")
    if not ollama_bin:
        print("  Ollama LLM    : Not found on PATH (using Fallback mode)")
        return
    print("  Ollama LLM    : Starting 'ollama serve' in background...")
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen(
        [ollama_bin, "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creation_flags,
    )
    for _ in range(20):
        if _is_port_open("127.0.0.1", 11434):
            print("  Ollama LLM    : Online (127.0.0.1:11434)")
            return
        time.sleep(0.4)
    print("  Ollama LLM    : Timed out starting (using Fallback mode)")


def _open_browser_when_ready(url: str):
    time.sleep(1.5)
    webbrowser.open(url)


if __name__ == "__main__":
    host = "127.0.0.1"
    port = 8000
    url = f"http://{host}:{port}"

    print("=" * 65)
    print("  GPON AI FAULT DIAGNOSIS — SHOWCASE COMMAND CENTER")
    print("=" * 65)
    _ensure_ollama_running()
    print(f"  Dashboard URL : {url}")
    print("  Mode          : Offline High-Speed Demo (No external DB/MQTT required)")
    print("  Press Ctrl+C to stop.\n")

    threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()
    uvicorn.run("showcase_server:app", host=host, port=port, log_level="warning")
