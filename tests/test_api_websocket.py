"""Tests for bidirectional real-time WebSocket route WS /v1/audio/speech/stream."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from cosyvoice_api.api.app import create_fastapi_app
from cosyvoice_api.serve.client import LocalWorkerClient
from tests.conftest import FakeEngine, make_test_settings


def test_websocket_bistream_binary_and_base64_modes(tmp_path: Path) -> None:
    settings = make_test_settings(tmp_path)
    engine = FakeEngine()
    client = TestClient(create_fastapi_app(worker=LocalWorkerClient(engine), settings=settings))

    # 1. Binary PCM mode
    with client.websocket_connect("/v1/audio/speech/stream") as ws:
        ws.send_json(
            {
                "type": "session.start",
                "voice": "qwen",
                "response_format": "pcm",
                "encoding": "binary",
            }
        )
        started = ws.receive_json()
        assert started["type"] == "session.started"
        assert started["sample_rate"] == 24000

        ws.send_json({"type": "text.delta", "text": "Hello, "})
        ws.send_json({"type": "text.delta", "text": "streaming world!"})
        ws.send_json({"type": "text.done"})

        binary_chunks: list[bytes] = []
        done_event = None
        while True:
            msg = ws.receive()
            if "bytes" in msg and msg["bytes"] is not None:
                binary_chunks.append(msg["bytes"])
            elif "text" in msg and msg["text"] is not None:
                import json

                payload = json.loads(msg["text"])
                if payload["type"] == "session.done":
                    done_event = payload
                    break

        assert len(binary_chunks) >= 2
        assert sum(len(c) for c in binary_chunks) > 0
        assert done_event is not None
        assert done_event["metrics"]["audio_duration_s"] > 0
        assert engine.bistream_texts[-1] == ["Hello, ", "streaming world!"]

    # 2. Base64 MP3 mode
    with client.websocket_connect("/v1/audio/speech/stream") as ws:
        ws.send_json(
            {
                "type": "session.start",
                "voice": "qwen",
                "response_format": "mp3",
                "encoding": "base64",
            }
        )
        assert ws.receive_json()["type"] == "session.started"
        ws.send_json({"type": "text.delta", "text": "Part one."})
        ws.send_json({"type": "text.delta", "text": "Part two."})
        ws.send_json({"type": "text.done"})

        audio_b64_parts: list[bytes] = []
        while True:
            event = ws.receive_json()
            if event["type"] == "audio.delta":
                audio_b64_parts.append(base64.b64decode(event["audio"]))
            elif event["type"] == "session.done":
                break
        assert len(b"".join(audio_b64_parts)) > 100


def test_websocket_auth_rejection_and_invalid_start_frame(tmp_path: Path) -> None:
    settings = make_test_settings(
        tmp_path,
        api_keys="ws-secret",
        cors_allow_origins="https://allowed.example",
    )
    engine = FakeEngine()
    client = TestClient(create_fastapi_app(worker=LocalWorkerClient(engine), settings=settings))

    # Missing auth -> 4401
    with (
        pytest.raises(WebSocketDisconnect) as exc_info,
        client.websocket_connect("/v1/audio/speech/stream"),
    ):
        pass
    assert exc_info.value.code == 4401

    # Disallowed Origin -> 4403
    with (
        pytest.raises(WebSocketDisconnect) as origin_exc,
        client.websocket_connect(
            "/v1/audio/speech/stream?api_key=ws-secret",
            headers={"Origin": "https://evil.example"},
        ),
    ):
        pass
    assert origin_exc.value.code == 4403

    # Sec-WebSocket-Protocol: bearer.<key> auth + Opus reports 48000 Hz
    with client.websocket_connect(
        "/v1/audio/speech/stream",
        subprotocols=["bearer.ws-secret"],
        headers={"Origin": "https://allowed.example"},
    ) as ws:
        ws.send_json(
            {
                "type": "session.start",
                "voice": "qwen",
                "response_format": "opus",
                "encoding": "base64",
            }
        )
        started = ws.receive_json()
        assert started["type"] == "session.started"
        assert started["sample_rate"] == 48000
        ws.send_json({"type": "text.delta", "text": "Opus check"})
        ws.send_json({"type": "text.done"})
        while True:
            ev = ws.receive_json()
            if ev["type"] == "session.done":
                break

    # Valid query param auth + invalid voice sends structured error frame
    with client.websocket_connect("/v1/audio/speech/stream?api_key=ws-secret") as ws:
        ws.send_json({"type": "session.start", "voice": "missing_voice"})
        err = ws.receive_json()
        assert err["type"] == "error"
        assert "not found" in err["error"]["message"].lower()


def test_websocket_empty_cors_same_origin_and_redacted_validation_error(tmp_path: Path) -> None:
    settings = make_test_settings(tmp_path, cors_allow_origins="")
    engine = FakeEngine()
    client = TestClient(create_fastapi_app(worker=LocalWorkerClient(engine), settings=settings))

    # Empty CORS_ALLOW_ORIGINS rejects cross-origin browser connections with 4403
    with (
        pytest.raises(WebSocketDisconnect) as cross_exc,
        client.websocket_connect(
            "/v1/audio/speech/stream",
            headers={"Origin": "https://evil.example"},
        ),
    ):
        pass
    assert cross_exc.value.code == 4403

    # Same-origin (matching Host: testserver) is allowed and validation errors omit raw input
    with client.websocket_connect(
        "/v1/audio/speech/stream",
        headers={"Origin": "http://testserver"},
    ) as ws:
        ws.send_json(
            {
                "type": "session.start",
                "voice": "qwen",
                "speed": "INVALID_LARGE_INPUT_SENTINEL",
            }
        )
        err = ws.receive_json()
        assert err["type"] == "error"
        assert "INVALID_LARGE_INPUT_SENTINEL" not in err["error"]["message"]

    # Non-browser clients without Origin header remain allowed
    with client.websocket_connect("/v1/audio/speech/stream") as ws:
        ws.send_json({"type": "session.start", "voice": "qwen"})
        assert ws.receive_json()["type"] == "session.started"
        ws.send_json({"type": "text.done"})
        assert ws.receive_json()["type"] == "session.done"

    # Malformed IPv6 Origin and scheme-less Origin must return 4403 (never 500 ValueError)
    for bad_origin in ("http://[invalid", "//testserver", "javascript://testserver"):
        with (
            pytest.raises(WebSocketDisconnect) as bad_exc,
            client.websocket_connect(
                "/v1/audio/speech/stream",
                headers={"Origin": bad_origin},
            ),
        ):
            pass
        assert bad_exc.value.code == 4403

    # Direct wss:// upgrade rejects downgraded http:// Origin while allowing https:// Origin
    from types import SimpleNamespace

    from cosyvoice_api.api.auth import verify_websocket_origin

    wss_http_origin = SimpleNamespace(
        headers={"origin": "http://api.example", "host": "api.example"},
        url=SimpleNamespace(scheme="wss"),
    )
    wss_https_origin = SimpleNamespace(
        headers={"origin": "https://api.example", "host": "api.example"},
        url=SimpleNamespace(scheme="wss"),
    )
    assert verify_websocket_origin(wss_http_origin, []) is False  # type: ignore[arg-type]
    assert verify_websocket_origin(wss_https_origin, []) is True  # type: ignore[arg-type]
