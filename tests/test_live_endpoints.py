"""
Unit tests for Real-Data API Endpoints in src/dashboard/app.py.
Verifies response schemas, status codes, and deterministic fallback behaviour.
"""

import os
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.app import app
from src.dashboard.live_stream import stream_hub


class TestLiveEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_endpoint(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["mode"], "REAL_DATA_ONLY")
        self.assertEqual(data["channel_id"], "3591448")

    def test_live_hardware_endpoint(self):
        resp = self.client.get("/api/live/hardware?results=25&window=all")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("series", data)
        self.assertIn("twin", data)
        self.assertIn("stats", data)
        self.assertIn("rul", data)
        self.assertIn("anomalies", data)
        self.assertEqual(data["channel_id"], "3591448")

    def test_live_hardware_history_endpoint(self):
        resp = self.client.get("/api/live/hardware/history?results=20")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("series", data)
        self.assertIn("total_samples", data)

    def test_analysis_stats_endpoint(self):
        resp = self.client.get("/api/analysis/stats?results=25")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("stats", data)
        self.assertIn("baseline", data)
        self.assertIn("correlations", data)
        self.assertIn("data_quality", data)

    def test_analysis_model_endpoint(self):
        resp = self.client.get("/api/analysis/model?results=25")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "success")
        self.assertIn("ml_inference", data)
        self.assertIn("honest_rul", data)
        self.assertIn("model_card", data)
        self.assertIn("federated_benchmark", data)

    def test_analysis_retrain_endpoint(self):
        resp = self.client.post("/api/analysis/retrain", json={"results": 30})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("status", data)

    def test_analysis_insights_fallback_endpoint(self):
        # Even without ANTHROPIC_API_KEY, must never crash or return 500
        resp = self.client.post("/api/analysis/insights", json={"force_refresh": True})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "success")
        self.assertIn("markdown", data)
        self.assertIn("source", data)

    def test_export_csv_endpoint(self):
        resp = self.client.get("/api/live/export.csv?results=15")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/csv", resp.headers["content-type"])
        self.assertIn("temperature_c", resp.text)
        self.assertIn("vibration_g", resp.text)

    def test_simulated_endpoints_removed(self):
        # Verifies old simulated endpoints are removed
        r1 = self.client.get("/api/telemetry/stream")
        self.assertEqual(r1.status_code, 404)
        r2 = self.client.post("/api/digital-twin/step", json={"steps": 1})
        self.assertEqual(r2.status_code, 404)
        r3 = self.client.post("/api/digital-twin/what-if", json={"client_id": "client_1"})
        self.assertEqual(r3.status_code, 404)

    def test_direct_ingest_merges_with_thingspeak_backup(self):
        stream_hub.clear()
        try:
            packet = {
                "field1": 27.4,
                "field2": 58.2,
                "field5": 0.285,
                "field7": 1,
                "field8": 1,
                "status": "ABNORMAL VIBRATION - BUZZER ON",
            }
            post_resp = self.client.post("/api/live/ingest", json=packet)
            self.assertEqual(post_resp.status_code, 200)
            post_data = post_resp.json()
            self.assertEqual(post_data["status"], "accepted")
            self.assertEqual(post_data["stream_mode"], "DIRECT_1S")
            self.assertAlmostEqual(post_data["sample"]["vibration_g"], 0.285, places=4)

            hw_resp = self.client.get("/api/live/hardware?results=25")
            self.assertEqual(hw_resp.status_code, 200)
            hw_data = hw_resp.json()
            self.assertEqual(hw_data["stream_mode"], "DIRECT_1S")
            self.assertEqual(hw_data["source"], "DIRECT_LOCAL_1S")
            self.assertAlmostEqual(hw_data["latest"]["vibration_g"], 0.285, places=4)
            self.assertEqual(hw_data["latest"]["esp32_alert"], 1)
            self.assertTrue(hw_data["direct_stream"]["active"])
        finally:
            stream_hub.clear()

    def test_websocket_esp32_ingest(self):
        stream_hub.clear()
        try:
            with self.client.websocket_connect("/ws/esp32") as ws:
                ws.send_json({"temperature_c": 26.1, "humidity_pct": 61.0, "vibration_g": 0.0312, "esp32_alert": 0})
                ack = ws.receive_json()
                self.assertEqual(ack["status"], "accepted")
                self.assertEqual(ack["alert"], 0)
                self.assertIn("entry_id", ack)
        finally:
            stream_hub.clear()

    def test_sse_stream_vercel_fallback_mode(self):
        stream_hub.clear()
        with patch.dict(os.environ, {"VERCEL": "1"}):
            with self.client.stream("GET", "/api/live/stream?results=15") as resp:
                self.assertEqual(resp.status_code, 200)
                self.assertIn("text/event-stream", resp.headers["content-type"])
                body = "".join(resp.iter_text())
                self.assertIn("event: telemetry", body)
                self.assertIn("event: mode", body)
                self.assertIn('"serverless": true', body)


if __name__ == "__main__":
    unittest.main()

