"""Initial structure and API route tests for PolyVoice AI backend."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import settings
from app.main import app


def test_settings_defaults() -> None:
    """Verify default configuration values."""
    assert settings.app_name == "PolyVoice AI"
    assert settings.sample_rate_hz == 16000
    assert settings.channels == 1
    assert settings.frame_duration_ms == 20
    assert settings.whisper_model_size == "tiny"
    assert settings.whisper_device == "cpu"
    assert settings.whisper_compute_type == "int8"


def test_web_ui_served_at_root() -> None:
    """Verify GET / serves the PolyVoice AI Web UI."""
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "PolyVoice AI" in response.text


def test_health_endpoint() -> None:
    """Verify FastAPI app imports cleanly and /health returns 200 OK."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "PolyVoice AI"}


def test_telephony_webhook_not_implemented() -> None:
    """Verify telephony webhook placeholder returns 501 Not Implemented."""
    client = TestClient(app)
    response = client.post("/telephony/webhook")
    assert response.status_code == 501


def test_websocket_call_connection_and_ping() -> None:
    """Verify WebSocket call endpoint accepts connections and responds to ping."""
    client = TestClient(app)
    with client.websocket_connect("/ws/calls/test-session?speaker_id=alice") as websocket:
        connected = websocket.receive_json()
        assert connected == {
            "type": "connected",
            "session_id": "test-session",
            "speaker_id": "alice",
            "participants": ["alice"],
        }
        websocket.send_json({"type": "ping"})
        assert websocket.receive_json() == {"type": "pong"}
