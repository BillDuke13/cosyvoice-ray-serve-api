"""Tests for OpenAI-compatible /v1/audio/speech, /v1/models, auth, and CORS."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from fastapi.testclient import TestClient

from cosyvoice_api.api.app import create_fastapi_app
from cosyvoice_api.engine.protocol import SynthesisMode
from cosyvoice_api.serve.client import LocalWorkerClient
from tests.conftest import FakeEngine, make_test_settings, make_wav_bytes


def _make_client(
    tmp_path: Path,
    *,
    api_keys: str = "",
    cors_allow_origins: str = "*",
    loaded: bool = True,
) -> tuple[TestClient, FakeEngine]:
    settings = make_test_settings(
        tmp_path,
        api_keys=api_keys,
        cors_allow_origins=cors_allow_origins,
    )
    engine = FakeEngine(loaded=loaded)
    app = create_fastapi_app(worker=LocalWorkerClient(engine), settings=settings)
    return TestClient(app), engine


def test_openai_models_and_speech_buffered_streaming_and_sse(tmp_path: Path) -> None:
    client, engine = _make_client(tmp_path)

    models_resp = client.get("/v1/models")
    assert models_resp.status_code == 200
    body = models_resp.json()
    assert body["object"] == "list"
    model_ids = [m["id"] for m in body["data"]]
    assert "cosyvoice3" in model_ids
    assert "cosyvoice3-rl" in model_ids

    # 1. Buffered MP3 (cross-lingual over built-in voice)
    mp3_resp = client.post(
        "/v1/audio/speech",
        json={
            "model": "cosyvoice3",
            "input": "Hello world",
            "voice": "qwen",
            "response_format": "mp3",
        },
    )
    assert mp3_resp.status_code == 200
    assert mp3_resp.headers["content-type"].startswith("audio/mpeg")
    assert "x-request-id" in mp3_resp.headers
    assert len(mp3_resp.content) > 100
    assert engine.requests[0].mode == SynthesisMode.CROSS_LINGUAL
    assert engine.requests[0].text == "Hello world"

    # 2. Buffered Opus with instructions -> INSTRUCT mode + 48000 Hz sample-rate header
    opus_resp = client.post(
        "/v1/audio/speech",
        json={
            "model": "cosyvoice3",
            "input": "Speak joyfully",
            "voice": "qwen",
            "instructions": "Speak cheerfully.",
            "response_format": "opus",
        },
    )
    assert opus_resp.status_code == 200
    assert opus_resp.headers["content-type"].startswith("audio/ogg")
    assert opus_resp.headers["x-audio-sample-rate"] == "48000"
    assert engine.requests[1].mode == SynthesisMode.INSTRUCT
    assert (
        engine.requests[1].instruction
        == "You are a helpful assistant. Speak cheerfully.<|endofprompt|>"
    )

    # 3. Raw streaming PCM
    pcm_resp = client.post(
        "/v1/audio/speech",
        json={
            "model": "cosyvoice3",
            "input": "Stream PCM",
            "voice": "qwen",
            "response_format": "pcm",
            "stream": True,
        },
    )
    assert pcm_resp.status_code == 200
    assert pcm_resp.headers["content-type"].startswith("audio/pcm")
    assert len(pcm_resp.content) == 4800 * 2  # 0.2s * 24000 * 2 bytes

    # 4. OpenAI SSE streaming works even without explicit stream=True
    sse_resp = client.post(
        "/v1/audio/speech",
        json={
            "model": "cosyvoice3",
            "input": "Stream SSE",
            "voice": "qwen",
            "response_format": "pcm",
            "stream_format": "sse",
        },
    )
    assert sse_resp.status_code == 200
    assert sse_resp.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(line.removeprefix("data: "))
        for line in sse_resp.text.splitlines()
        if line.startswith("data: ")
    ]
    assert any(e["type"] == "speech.audio.delta" for e in events)
    assert events[-1]["type"] == "speech.audio.done"

    # 5. Inline base64 ref_audio + ref_text -> ZERO_SHOT mode
    wav_b64 = base64.b64encode(make_wav_bytes(duration_s=0.3)).decode("ascii")
    zs_resp = client.post(
        "/v1/audio/speech",
        json={
            "model": "cosyvoice3",
            "input": "Cloned inline",
            "ref_audio": f"data:audio/wav;base64,{wav_b64}",
            "ref_text": "Transcript of clip.",
            "response_format": "wav",
            "seed": 42,
        },
    )
    assert zs_resp.status_code == 200
    assert zs_resp.headers["content-type"].startswith("audio/wav")
    assert engine.requests[-1].mode == SynthesisMode.ZERO_SHOT
    assert (
        engine.requests[-1].prompt_text
        == "You are a helpful assistant.<|endofprompt|>Transcript of clip."
    )
    assert engine.requests[-1].seed == 42

    # 6. Unknown voice & unknown route -> 404 OpenAI error envelope; invalid speed -> 422
    not_found = client.post("/v1/audio/speech", json={"input": "Hi", "voice": "nonexistent"})
    assert not_found.status_code == 404
    assert not_found.json()["error"]["type"] == "not_found_error"

    unknown_route = client.get("/v1/does-not-exist")
    assert unknown_route.status_code == 404
    assert unknown_route.json()["error"]["type"] == "not_found_error"
    assert "x-request-id" in unknown_route.headers

    bad_speed = client.post("/v1/audio/speech", json={"input": "Hi", "speed": 5.0})
    assert bad_speed.status_code == 422
    assert bad_speed.json()["error"]["type"] == "validation_error"


def test_bearer_api_key_auth_and_cors(tmp_path: Path) -> None:
    client, _engine = _make_client(
        tmp_path,
        api_keys="secret-token-123",
        cors_allow_origins="https://app.example",
    )

    # /v1/health and /v1/ready remain accessible without auth
    assert client.get("/v1/health").status_code == 200
    assert client.get("/v1/ready").status_code == 200

    # Protected endpoints reject missing/wrong/non-ASCII Bearer tokens cleanly with 401 (never 500)
    from cosyvoice_api.api.auth import _token_matches

    assert _token_matches("café🔑", frozenset({"secret-token-123"})) is False
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert (
        client.get("/v1/models", headers={b"Authorization": b"Bearer caf\xe9"}).status_code == 401
    )
    assert (
        client.get("/v1/models", headers={"Authorization": "Bearer secret-token-123"}).status_code
        == 200
    )

    # Malicious X-Request-ID is replaced rather than echoed verbatim
    resp = client.get("/v1/health", headers={"X-Request-ID": "bad id with spaces"})
    assert resp.headers["x-request-id"] != "bad id with spaces"

    # CORS checks + exposed headers
    allowed = client.get("/v1/health", headers={"Origin": "https://app.example"})
    assert allowed.headers.get("access-control-allow-origin") == "https://app.example"
    exposed = allowed.headers.get("access-control-expose-headers", "")
    assert "X-Request-ID" in exposed
    assert "X-Audio-Sample-Rate" in exposed
    blocked = client.get("/v1/health", headers={"Origin": "https://evil.example"})
    assert blocked.headers.get("access-control-allow-origin") is None

    # Oversized inline base64 ref_audio returns HTTP 413
    small_settings = make_test_settings(tmp_path, max_ref_bytes=1024)
    small_client = TestClient(
        create_fastapi_app(worker=LocalWorkerClient(FakeEngine()), settings=small_settings)
    )
    big_b64 = base64.b64encode(b"A" * 2048).decode("ascii")
    over = small_client.post("/v1/audio/speech", json={"input": "Hi", "ref_audio": big_b64})
    assert over.status_code == 413
    assert over.json()["error"]["type"] == "payload_too_large"


def test_streaming_mid_stream_failure_propagates_and_does_not_leak_active_streams(
    tmp_path: Path,
) -> None:
    from unittest.mock import patch

    import pytest

    from cosyvoice_api.observability import ACTIVE_STREAMS

    baseline = ACTIVE_STREAMS._value.get()

    # 1. Mid-stream worker exception after headers are sent must propagate (not be swallowed)
    failing_engine = FakeEngine(fail_mid_stream=True)
    failing_app = create_fastapi_app(
        worker=LocalWorkerClient(failing_engine),
        settings=make_test_settings(tmp_path),
    )
    failing_client = TestClient(failing_app, raise_server_exceptions=True)
    with pytest.raises(RuntimeError, match="synthetic mid-stream failure"):
        failing_client.post(
            "/v1/audio/speech",
            json={"input": "Fail mid stream", "response_format": "pcm", "stream": True},
        )
    assert ACTIVE_STREAMS._value.get() == baseline

    # 2. Encoder initialization failure inside stream body must also decrement ACTIVE_STREAMS
    ok_app = create_fastapi_app(
        worker=LocalWorkerClient(FakeEngine()),
        settings=make_test_settings(tmp_path),
    )
    ok_client = TestClient(ok_app, raise_server_exceptions=True)
    with (
        patch(
            "cosyvoice_api.api.streaming.StreamingAudioEncoder",
            side_effect=RuntimeError("encoder init boom"),
        ),
        pytest.raises(RuntimeError, match="encoder init boom"),
    ):
        ok_client.post(
            "/v1/audio/speech",
            json={"input": "Fail encoder init", "response_format": "mp3", "stream": True},
        )
    assert ACTIVE_STREAMS._value.get() == baseline


def test_http_streaming_mid_send_disconnect_and_chunked_oversized_413(tmp_path: Path) -> None:
    import asyncio

    from starlette.types import Message

    from cosyvoice_api.observability import ACTIVE_STREAMS

    # 1. Mid-send client disconnect must close body_iterator + worker stream (no deadlock/leak)
    baseline = ACTIVE_STREAMS._value.get()
    worker = LocalWorkerClient(FakeEngine())
    app = create_fastapi_app(worker=worker, settings=make_test_settings(tmp_path))

    async def _run_disconnect_then_second_request() -> None:
        req_body = json.dumps(
            {"input": "Disconnect mid send", "response_format": "pcm", "stream": True}
        ).encode("utf-8")
        body_sent = False
        first_chunk_sent = asyncio.Event()

        async def _receive() -> Message:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": req_body, "more_body": False}
            await first_chunk_sent.wait()
            return {"type": "http.disconnect"}

        async def _send(message: Message) -> None:
            if message["type"] == "http.response.body" and message.get("body"):
                first_chunk_sent.set()
                # Yield control while Starlette's listen_for_disconnect receives http.disconnect
                await asyncio.sleep(0.05)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/audio/speech",
            "raw_path": b"/v1/audio/speech",
            "query_string": b"",
            "headers": [
                (b"host", b"testserver"),
                (b"content-type", b"application/json"),
                (b"content-length", str(len(req_body)).encode("ascii")),
            ],
        }
        await app(scope, _receive, _send)

        # Immediately after disconnect returns: lock is free and ACTIVE_STREAMS returned to baseline
        assert worker._lock.locked() is False
        assert ACTIVE_STREAMS._value.get() == baseline

    asyncio.run(_run_disconnect_then_second_request())

    # Subsequent request completes cleanly without deadlocking on LocalWorkerClient._lock
    client = TestClient(app)
    resp = client.post(
        "/v1/audio/speech",
        json={"input": "Still healthy", "response_format": "pcm", "stream": True},
    )
    assert resp.status_code == 200
    assert len(resp.content) > 0

    # 2. Chunked request WITHOUT Content-Length exceeding max_http_request_bytes returns HTTP 413
    small_settings = make_test_settings(tmp_path, max_ref_bytes=1024)
    small_app = create_fastapi_app(worker=LocalWorkerClient(FakeEngine()), settings=small_settings)

    async def _run_chunked_oversized() -> tuple[int, dict[bytes, bytes], bytes]:
        # Exceed small_settings.max_http_request_bytes via chunked body with NO Content-Length
        limit = small_settings.max_http_request_bytes
        chunk_data = b"x" * (limit // 2 + 1024)
        chunks = [b'{"input":"' + chunk_data, chunk_data + b'"}']
        idx = 0

        async def _receive() -> Message:
            nonlocal idx
            if idx < len(chunks):
                body = chunks[idx]
                idx += 1
                return {"type": "http.request", "body": body, "more_body": idx < len(chunks)}
            return {"type": "http.disconnect"}

        status_code = 0
        resp_headers: dict[bytes, bytes] = {}
        resp_body = bytearray()

        async def _send(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                resp_headers.update(dict(message.get("headers") or ()))
            elif message["type"] == "http.response.body":
                resp_body.extend(message.get("body", b""))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/audio/speech",
            "raw_path": b"/v1/audio/speech",
            "query_string": b"",
            "headers": [
                (b"host", b"testserver"),
                (b"content-type", b"application/json"),
            ],
        }
        await small_app(scope, _receive, _send)
        return status_code, resp_headers, bytes(resp_body)

    code, hdrs, raw_body = asyncio.run(_run_chunked_oversized())
    assert code == 413
    assert b"x-request-id" in hdrs
    assert json.loads(raw_body)["error"]["type"] == "payload_too_large"
