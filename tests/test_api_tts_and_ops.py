"""Tests for /v1/tts/*, /v1/voices, /v1/health, /v1/ready, /v1/config, /metrics, and OpenAPI."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from cosyvoice_api.api.app import create_fastapi_app
from cosyvoice_api.engine.protocol import SynthesisMode
from cosyvoice_api.serve.client import LocalWorkerClient
from tests.conftest import FakeEngine, make_test_settings, make_wav_bytes


def test_native_tts_endpoints_and_upload_limits(tmp_path: Path) -> None:
    wav = make_wav_bytes(duration_s=0.3)
    settings = make_test_settings(tmp_path, max_ref_bytes=len(wav) + 128)
    engine = FakeEngine()
    client = TestClient(create_fastapi_app(worker=LocalWorkerClient(engine), settings=settings))

    # Zero-shot
    zs = client.post(
        "/v1/tts/zero-shot",
        data={
            "text": "Clone me",
            "reference_text": "Original transcript",
            "response_format": "flac",
            "stream": "false",
        },
        files={"reference_audio": ("ref.wav", wav, "audio/wav")},
    )
    assert zs.status_code == 200
    assert zs.headers["content-type"].startswith("audio/flac")
    assert engine.requests[0].mode == SynthesisMode.ZERO_SHOT

    # Cross-lingual streaming AAC
    cl = client.post(
        "/v1/tts/cross-lingual",
        data={"text": "Bonjour", "response_format": "aac", "stream": "true"},
        files={"reference_audio": ("ref.wav", wav, "audio/wav")},
    )
    assert cl.status_code == 200
    assert cl.headers["content-type"].startswith("audio/aac")
    assert engine.requests[1].mode == SynthesisMode.CROSS_LINGUAL

    # Instruct
    inst = client.post(
        "/v1/tts/instruct",
        json={
            "text": "Good day",
            "instruction": "Whisper softly",
            "voice": "qwen",
            "response_format": "wav",
        },
    )
    assert inst.status_code == 200
    assert inst.headers["content-type"].startswith("audio/wav")
    assert engine.requests[2].mode == SynthesisMode.INSTRUCT

    # Voice conversion
    vc = client.post(
        "/v1/tts/voice-conversion",
        data={"voice": "qwen", "response_format": "pcm"},
        files={"source_audio": ("src.wav", wav, "audio/wav")},
    )
    assert vc.status_code == 200
    assert engine.requests[3].mode == SynthesisMode.VOICE_CONVERSION
    assert engine.requests[3].source_audio_bytes == wav

    # Oversized upload -> 413
    oversized = client.post(
        "/v1/tts/cross-lingual",
        data={"text": "Too big"},
        files={"reference_audio": ("big.wav", b"0" * (len(wav) + 512), "audio/wav")},
    )
    assert oversized.status_code == 413
    assert oversized.json()["error"]["type"] == "payload_too_large"


def test_voices_crud_ops_metrics_and_removed_legacy_routes(tmp_path: Path) -> None:
    settings = make_test_settings(tmp_path)
    engine = FakeEngine()
    app = create_fastapi_app(worker=LocalWorkerClient(engine), settings=settings)
    client = TestClient(app)

    # Register custom voice
    wav = make_wav_bytes(duration_s=0.3)
    created = client.post(
        "/v1/voices",
        data={"voice_id": "narrator", "reference_text": "Sample text", "description": "Studio"},
        files={"reference_audio": ("n.wav", wav, "audio/wav")},
    )
    assert created.status_code == 201
    assert created.json()["voice_id"] == "narrator"

    listing = client.get("/v1/voices")
    assert listing.status_code == 200
    ids = [v["voice_id"] for v in listing.json()["voices"]]
    assert ids == ["qwen", "narrator"]

    # Built-in voice cannot be deleted (403)
    assert client.delete("/v1/voices/qwen").status_code == 403

    # Custom voice deletion evicts worker cache
    deleted = client.delete("/v1/voices/narrator")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert "narrator" in engine.evicted_voices

    # Operational endpoints & Prometheus metrics
    assert client.get("/v1/health").json()["status"] == "ok"
    ready = client.get("/v1/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"

    cfg = client.get("/v1/config")
    assert cfg.status_code == 200
    assert cfg.json()["model_variant"] == "rl"
    assert cfg.json()["topology"]["architecture"] == "decoupled-ingress-worker"

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "cosyvoice_requests_total" in metrics_resp.text

    # Unhealthy worker returns 503 on /v1/ready
    engine.close()
    assert client.get("/v1/ready").status_code == 503

    # OpenAPI schema contains all v1 paths and NONE of the removed legacy paths
    schema_paths = app.openapi()["paths"]
    for expected in (
        "/v1/health",
        "/v1/ready",
        "/v1/config",
        "/v1/models",
        "/v1/audio/speech",
        "/v1/tts/zero-shot",
        "/v1/tts/cross-lingual",
        "/v1/tts/instruct",
        "/v1/tts/voice-conversion",
        "/v1/voices",
        "/v1/voices/{voice_id}",
    ):
        assert expected in schema_paths

    for removed in (
        "/tts",
        "/zero_shot_tts",
        "/cross_lingual_tts",
        "/instruct_tts",
        "/health",
        "/config",
    ):
        assert removed not in schema_paths
        assert client.get(removed).status_code == 404
