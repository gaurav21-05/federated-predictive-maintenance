"""
CLI Launcher for Industrial IoT Federated Predictive Maintenance Dashboard
Starts the FastAPI backend and serves the interactive web application.
"""

import argparse
import sys
from pathlib import Path
import uvicorn

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _detect_lan_ip() -> str:
    """Best-effort detection of LAN IPv4 address for ESP32 direct Wi-Fi ingest."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def main():
    parser = argparse.ArgumentParser(description="Start Industrial IoT Predictive Maintenance Dashboard")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host address to bind (default: 0.0.0.0 for localhost + ESP32 LAN ingest)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")

    args = parser.parse_args()
    lan_ip = _detect_lan_ip()

    print("=" * 72)
    print("  INDUSTRIAL IoT FEDERATED PREDICTIVE MAINTENANCE DASHBOARD")
    print("=" * 72)
    print(f"  [+] Local URL:        http://127.0.0.1:{args.port}")
    print(f"  [+] ESP32 1s Ingest:  http://{lan_ip}:{args.port}/api/live/ingest")
    print(f"  [+] ESP32 WebSocket:  ws://{lan_ip}:{args.port}/ws/esp32")
    print(f"  [+] Browser SSE:      http://127.0.0.1:{args.port}/api/live/stream")
    print(f"  [+] API Docs:         http://127.0.0.1:{args.port}/docs")
    print(f"  [+] Serving static UI from public/")
    print("=" * 72)

    uvicorn.run(
        "src.dashboard.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
