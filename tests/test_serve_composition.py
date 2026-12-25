"""Tests for Ray Serve 2.61 decoupled Ingress + Worker deployments, serve_config.yaml, and CLI."""

from __future__ import annotations

import asyncio
import queue
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml
from fastapi.testclient import TestClient

from cosyvoice_api import app as default_ray_app
from cosyvoice_api import build_app
from cosyvoice_api.cli import build_parser
from cosyvoice_api.engine.protocol import (
    ReferenceAudioPayload,
    SynthesisMode,
    SynthesisRequest,
)
from cosyvoice_api.serve.client import LocalWorkerClient, RayWorkerClient
from cosyvoice_api.serve.ingress import CosyVoiceIngressImpl, create_ingress_deployment
from cosyvoice_api.serve.worker import (
    CosyVoiceWorkerImpl,
    build_worker_actor_options,
    create_worker_deployment,
)
from tests.conftest import FakeEngine, make_test_settings, make_wav_bytes


def test_ray_serve_decoupled_binding_and_late_bound_ingress(tmp_path: Path) -> None:
    """Exercise Ray Serve 2.61 late-bound @serve.ingress() + __serve_build_asgi_app__ end to end."""
    assert default_ray_app is not None
    settings = make_test_settings(tmp_path, worker_min_replicas=0)
    bound_app = build_app(settings)
    assert bound_app is not None

    # Verify Worker deployment autoscaling supports scale-to-zero
    worker_dep = create_worker_deployment(settings)
    assert worker_dep.name == "CosyVoiceWorker"
    assert worker_dep._deployment_config.autoscaling_config.min_replicas == 0

    ingress_dep = create_ingress_deployment(settings)
    assert ingress_dep.name == "CosyVoiceIngress"
    assert ingress_dep.ray_actor_options["num_gpus"] == 0

    # Exercise Ray Serve 2.61's exact late-bound replica initialization sequence
    # (__init__ -> __serve_build_asgi_app__ -> _set_asgi_app -> lifespan startup/shutdown)
    # while avoiding CPython GC calling ASGIIngressWrapper's async __del__ outside an event loop.
    ingress_cls: Any = CosyVoiceIngressImpl

    async def _async_init(self: Any, *args: Any, **kwargs: Any) -> None:
        await ingress_cls.__init__(self, *args, **kwargs)

    testable_cls: Any = type(
        "_TestableIngress",
        (ingress_cls,),
        {"__init__": _async_init, "__del__": lambda self: None},
    )

    engine = FakeEngine()
    instance: Any = testable_cls.__new__(testable_cls)

    async def _lifecycle() -> None:
        await instance.__init__(
            worker_handle=None,
            settings=settings,
            worker_client=LocalWorkerClient(engine),
        )
        built_app = instance.__serve_build_asgi_app__()
        instance._set_asgi_app(built_app)
        await instance._run_asgi_lifespan_startup()

    async def _shutdown() -> None:
        await ingress_cls.__del__(instance)

    asyncio.run(_lifecycle())
    try:
        asgi_app = instance.app
        assert "/v1/audio/speech" in asgi_app.openapi()["paths"]

        client = TestClient(asgi_app)
        assert client.get("/v1/health").status_code == 200
        assert client.get("/v1/ready").status_code == 200
        resp = client.post(
            "/v1/audio/speech", json={"input": "Ray Serve 2.61", "response_format": "pcm"}
        )
        assert resp.status_code == 200
        assert len(resp.content) > 0
    finally:
        asyncio.run(_shutdown())


def test_worker_impl_health_streaming_bistream_and_reconfigure(tmp_path: Path) -> None:
    settings = make_test_settings(tmp_path)
    engine = FakeEngine()
    worker = CosyVoiceWorkerImpl(settings=settings, engine=engine)

    # check_health passes when loaded and raises once closed
    worker.check_health()

    async def _exercise() -> None:
        h = await worker.health()
        assert h["ready"] is True

        ref = ReferenceAudioPayload(
            raw_bytes=make_wav_bytes(duration_s=0.3),
            content_sha256="deadbeef",
            voice_id="qwen",
        )
        req = SynthesisRequest(
            mode=SynthesisMode.CROSS_LINGUAL,
            text="You are a helpful assistant.<|endofprompt|>Hello",
            reference=ref,
            stream=True,
        )
        chunks = [c async for c in worker.synthesize_stream(req)]
        assert len(chunks) == 2

        # Exercise bistream consuming a queue (same get(block, timeout) contract as RayQueue)
        q: queue.Queue[str | None] = queue.Queue()
        q.put("Chunk A ")
        q.put("Chunk B")
        q.put(None)
        bi_req = SynthesisRequest(
            mode=SynthesisMode.BISTREAM,
            reference=ref,
            prompt_text="You are a helpful assistant.<|endofprompt|>",
            stream=True,
        )
        bi_chunks = [c async for c in worker.bistream(bi_req, q)]
        assert len(bi_chunks) == 2
        assert engine.bistream_texts[-1] == ["Chunk A ", "Chunk B"]

        await worker.reconfigure({"speaker_cache_size": 32})

    asyncio.run(_exercise())
    worker.cleanup()
    with pytest.raises(RuntimeError, match="not loaded"):
        worker.check_health()


def test_ray_worker_client_scale_to_zero_readiness() -> None:
    class _SlowHandle:
        class _HealthMethod:
            async def remote(self) -> dict[str, object]:
                await asyncio.sleep(5.0)
                return {"ready": True}

        health = _HealthMethod()

    client = RayWorkerClient(_SlowHandle(), worker_min_replicas=0)
    status = asyncio.run(client.health())
    assert status["ready"] is True
    assert status["state"] == "scaled_to_zero"


def test_worker_actor_options_and_serve_config_yaml_and_cli(tmp_path: Path) -> None:
    settings = make_test_settings(tmp_path)
    with patch("cosyvoice_api.serve.worker.torch.cuda.is_available", return_value=False):
        opts = build_worker_actor_options(settings)
        assert "num_gpus" not in opts

    repo_root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((repo_root / "serve_config.yaml").read_text(encoding="utf-8"))
    assert cfg["applications"][0]["import_path"] == "cosyvoice_api:app"
    dep_names = {d["name"] for d in cfg["applications"][0]["deployments"]}
    assert dep_names == {"CosyVoiceIngress", "CosyVoiceWorker"}

    args = build_parser().parse_args(["--host", "127.0.0.1", "--port", "9090", "--standalone-asgi"])
    assert args.host == "127.0.0.1"
    assert args.port == 9090
    assert args.standalone_asgi is True
