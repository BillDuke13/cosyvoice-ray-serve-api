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


def test_ray_worker_client_scale_to_zero_readiness_and_timeout_cancel() -> None:
    called = 0

    class _CountingHandle:
        app_name = "cosyvoice_serve_app"

        class _HealthMethod:
            def __init__(self) -> None:
                self.cancelled = False

            def remote(self) -> Any:
                nonlocal called
                called += 1

                class _SlowResp:
                    def __init__(self, outer: Any) -> None:
                        self._outer = outer

                    def cancel(self) -> None:
                        self._outer.cancelled = True

                    def __await__(self) -> Any:
                        return asyncio.sleep(5.0).__await__()

                return _SlowResp(self)

        health = _HealthMethod()

    handle = _CountingHandle()
    client = RayWorkerClient(handle, worker_min_replicas=0)

    # 1. Control plane reports 0 RUNNING + HEALTHY -> returns scaled_to_zero WITHOUT calling handle
    with patch.object(client, "_query_worker_deployment_status", return_value=("HEALTHY", 0)):
        status = asyncio.run(client.health())
        assert status["ready"] is True
        assert status["state"] == "scaled_to_zero"
        assert called == 0
        # info() and evict_voice_cache() also avoid waking the worker
        assert asyncio.run(client.evict_voice_cache("qwen")) == 0
        s2z_info = asyncio.run(client.info())
        assert s2z_info.extra["scaled_to_zero"] is True
        assert called == 0

    # 2. Warm replica timing out -> cancels DeploymentResponse and reports unhealthy (never 200)
    with (
        patch.object(client, "_query_worker_deployment_status", return_value=("HEALTHY", 1)),
        patch("cosyvoice_api.serve.client.asyncio.wait_for", side_effect=TimeoutError),
    ):
        unhealthy = asyncio.run(client.health())
        assert unhealthy["ready"] is False
        assert unhealthy["state"] == "unhealthy"
        assert handle.health.cancelled is True


def test_worker_bistream_handles_ray_queue_empty_subclass_and_reconfigure_bool_guard(
    tmp_path: Path,
) -> None:
    from ray.util.queue import Empty as RayQueueEmpty

    class _RayEmptySubclass(RayQueueEmpty):
        """Mimics Ray's dynamic RayTaskError(Empty) subclass whose __name__ != 'Empty'."""

    _RayEmptySubclass.__name__ = "RayTaskError(Empty)"

    class _DelayedRayLikeQueue:
        def __init__(self) -> None:
            self._items: list[Any] = ["_EMPTY_", "Hello ", "Ray", None]

        def get(self, block: bool = True, timeout: float | None = None) -> Any:
            val = self._items.pop(0)
            if val == "_EMPTY_":
                raise _RayEmptySubclass()
            return val

    settings = make_test_settings(tmp_path)
    engine = FakeEngine()
    worker = CosyVoiceWorkerImpl(settings=settings, engine=engine)
    ref = ReferenceAudioPayload(
        raw_bytes=make_wav_bytes(duration_s=0.3),
        content_sha256="deadbeef",
        voice_id="qwen",
    )
    req = SynthesisRequest(
        mode=SynthesisMode.BISTREAM,
        reference=ref,
        prompt_text="You are a helpful assistant.<|endofprompt|>",
        stream=True,
    )

    async def _run() -> None:
        chunks = [c async for c in worker.bistream(req, _DelayedRayLikeQueue())]
        assert len(chunks) == 2
        assert engine.bistream_texts[-1] == ["Hello ", "Ray"]

        # Boolean speaker_cache_size must be ignored (not shrink cache to 1)
        await worker.reconfigure({"speaker_cache_size": True})
        assert engine.info().speaker_cache_maxsize == 64
        await worker.reconfigure({"speaker_cache_size": 16})
        assert engine.info().speaker_cache_maxsize == 16

    asyncio.run(_run())


def test_worker_actor_options_and_serve_config_yaml_and_cli(tmp_path: Path) -> None:
    from cosyvoice_api.config import WorkerSettings

    settings = make_test_settings(tmp_path).model_copy(
        update={"worker": WorkerSettings(num_gpus=1.0)}
    )
    with (
        patch("cosyvoice_api.serve.worker.ray.is_initialized", return_value=True),
        patch(
            "cosyvoice_api.serve.worker.ray.cluster_resources",
            return_value={"CPU": 8.0, "GPU": 2.0},
        ),
    ):
        gpu_opts = build_worker_actor_options(settings)
        assert gpu_opts["num_gpus"] == 1.0

    with (
        patch("cosyvoice_api.serve.worker.ray.is_initialized", return_value=True),
        patch("cosyvoice_api.serve.worker.ray.cluster_resources", return_value={"CPU": 8.0}),
    ):
        cpu_opts = build_worker_actor_options(settings)
        assert "num_gpus" not in cpu_opts

    repo_root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((repo_root / "serve_config.yaml").read_text(encoding="utf-8"))
    assert cfg["applications"][0]["import_path"] == "cosyvoice_api:app"
    dep_names = {d["name"] for d in cfg["applications"][0]["deployments"]}
    assert dep_names == {"CosyVoiceIngress", "CosyVoiceWorker"}

    args = build_parser().parse_args(["--host", "127.0.0.1", "--port", "9090", "--standalone-asgi"])
    assert args.host == "127.0.0.1"
    assert args.port == 9090
    assert args.standalone_asgi is True


def test_ray_worker_client_bistream_preserves_error_and_shuts_down_queue(tmp_path: Path) -> None:
    """Worker errors mid-bistream must propagate intact and always force-shutdown RayQueue."""
    from cosyvoice_api.engine.protocol import AudioChunk
    from tests.conftest import make_sine_wave

    created_queues: list[Any] = []

    class _FakeRayQueue:
        def __init__(
            self, *, maxsize: int = 0, actor_options: dict[str, Any] | None = None
        ) -> None:
            self.maxsize = maxsize
            self.actor_options = actor_options
            self.items: list[Any] = []
            self.shutdown_force: bool | None = None
            created_queues.append(self)

        async def put_async(self, item: Any) -> None:
            self.items.append(item)

        def shutdown(self, *, force: bool = False) -> None:
            self.shutdown_force = force

    class _FailingResponseGen:
        def __init__(self) -> None:
            self.cancelled = False
            self._yielded = False

        def cancel(self) -> None:
            self.cancelled = True

        def __aiter__(self) -> _FailingResponseGen:
            return self

        async def __anext__(self) -> AudioChunk:
            if not self._yielded:
                self._yielded = True
                return AudioChunk(
                    samples=make_sine_wave(duration_s=0.05, sample_rate=24000),
                    sample_rate=24000,
                    chunk_index=0,
                )
            raise RuntimeError("worker exploded mid-bistream")

    response_gen = _FailingResponseGen()

    class _FakeStreamHandle:
        class _BistreamMethod:
            def remote(self, request: Any, ray_queue: Any) -> _FailingResponseGen:
                return response_gen

        bistream = _BistreamMethod()

    class _FakeHandle:
        app_name = "cosyvoice_serve_app"

        def options(self, *, stream: bool = False) -> _FakeStreamHandle:
            assert stream is True
            return _FakeStreamHandle()

    async def _slow_text_chunks() -> Any:
        yield "delta-1"
        await asyncio.sleep(10.0)

    ref = ReferenceAudioPayload(
        raw_bytes=make_wav_bytes(duration_s=0.3),
        content_sha256="deadbeef",
        voice_id="qwen",
    )
    req = SynthesisRequest(
        mode=SynthesisMode.BISTREAM,
        reference=ref,
        prompt_text="You are a helpful assistant.<|endofprompt|>",
        stream=True,
    )
    client = RayWorkerClient(_FakeHandle())

    async def _run() -> list[AudioChunk]:
        received: list[AudioChunk] = []
        with patch("ray.util.queue.Queue", _FakeRayQueue):
            async for chunk in client.bistream(req, _slow_text_chunks()):
                received.append(chunk)
        return received

    with pytest.raises(RuntimeError, match="worker exploded mid-bistream"):
        asyncio.run(_run())

    assert response_gen.cancelled is True
    assert len(created_queues) == 1
    assert created_queues[0].actor_options == {"num_cpus": 0}
    assert created_queues[0].shutdown_force is True


def test_offline_gpu_actor_options_settings_overrides_and_bistream_slow_yield(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    from cosyvoice_api.config import Settings, WorkerSettings
    from cosyvoice_api.serve.application import build_app_from_args

    # 1. Offline serve deploy with RAY_ADDRESS or explicit num_gpus preserves num_gpus
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    monkeypatch.delenv("WORKER_NUM_GPUS", raising=False)
    default_settings = Settings(root_dir=tmp_path)
    explicit_gpu_settings = Settings(root_dir=tmp_path, worker=WorkerSettings(num_gpus=0.5))

    with (
        patch("cosyvoice_api.serve.worker.ray.is_initialized", return_value=False),
        patch("torch.cuda.is_available", return_value=False),
    ):
        # Default local CPU run omits num_gpus
        assert "num_gpus" not in build_worker_actor_options(default_settings)
        # Explicit WorkerSettings(num_gpus=0.5) preserves num_gpus
        assert build_worker_actor_options(explicit_gpu_settings)["num_gpus"] == 0.5
        # Remote RAY_ADDRESS preserves default num_gpus=1.0 even on CPU head node
        monkeypatch.setenv("RAY_ADDRESS", "ray://gpu-head:10001")
        assert build_worker_actor_options(default_settings)["num_gpus"] == 1.0

    # 2. build_app_from_args forwards settings_overrides into bound worker & ingress deployments
    bound_ingress = build_app_from_args({"api_keys": "arg-secret"})
    ingress_dep = bound_ingress._bound_deployment
    assert ingress_dep.init_kwargs["settings_overrides"] == {"api_keys": "arg-secret"}
    worker_dep = ingress_dep.init_args[0]._bound_deployment
    assert worker_dep.init_kwargs["settings_overrides"] == {"api_keys": "arg-secret"}

    worker_from_override = CosyVoiceWorkerImpl(
        settings_overrides={"root_dir": str(tmp_path), "api_keys": "arg-secret"},
        engine=FakeEngine(),
    )
    assert worker_from_override.settings.api_keys_set == frozenset({"arg-secret"})

    # 3. Bistream _text_iter refreshes idle timer AFTER slow yield synthesis
    class _SlowYieldEngine(FakeEngine):
        def stream_bistream(self, request: Any, text_chunks: Any, *, stop_event: Any = None) -> Any:
            collected: list[str] = []
            for idx, delta in enumerate(text_chunks):
                collected.append(delta)
                if idx == 0:
                    time.sleep(0.18)
                yield from super().stream_synthesize(request, stop_event=stop_event)
            self.bistream_texts.append(collected)

    class _GapQueue:
        def __init__(self) -> None:
            self._items: list[Any] = ["First ", "_EMPTY_", "Second", None]

        def get(self, block: bool = True, timeout: float | None = None) -> Any:
            val = self._items.pop(0)
            if val == "_EMPTY_":
                raise queue.Empty()
            return val

    slow_engine = _SlowYieldEngine()
    slow_worker = CosyVoiceWorkerImpl(settings=make_test_settings(tmp_path), engine=slow_engine)
    ref = ReferenceAudioPayload(
        raw_bytes=make_wav_bytes(duration_s=0.3),
        content_sha256="deadbeef",
        voice_id="qwen",
    )
    req = SynthesisRequest(
        mode=SynthesisMode.BISTREAM,
        reference=ref,
        prompt_text="You are a helpful assistant.<|endofprompt|>",
        stream=True,
    )

    async def _run_slow() -> None:
        chunks = [c async for c in slow_worker.bistream(req, _GapQueue(), idle_timeout_s=0.12)]
        assert len(chunks) >= 2
        assert slow_engine.bistream_texts[-1] == ["First ", "Second"]

    asyncio.run(_run_slow())


def test_bistream_full_queue_backpressure_and_remote_init_error_cleanup(tmp_path: Path) -> None:
    """Full-queue bursts preserve all deltas + EOF; remote() errors still shut down RayQueue."""
    import time

    from cosyvoice_api.engine.protocol import AudioChunk
    from tests.conftest import make_sine_wave

    ref = ReferenceAudioPayload(
        raw_bytes=make_wav_bytes(duration_s=0.3),
        content_sha256="deadbeef",
        voice_id="qwen",
    )
    req = SynthesisRequest(
        mode=SynthesisMode.BISTREAM,
        reference=ref,
        prompt_text="You are a helpful assistant.<|endofprompt|>",
        stream=True,
    )

    # 1. LocalWorkerClient.bistream: 64 deltas (full queue) with >1.0s initial consumer delay
    class _DelayedStartEngine(FakeEngine):
        def stream_bistream(self, request: Any, text_chunks: Any, *, stop_event: Any = None) -> Any:
            time.sleep(1.1)
            yield from super().stream_bistream(request, text_chunks, stop_event=stop_event)

    local_engine = _DelayedStartEngine()
    local_client = LocalWorkerClient(local_engine)

    async def _burst_64() -> Any:
        for i in range(64):
            yield f"d{i} "

    async def _run_local() -> list[AudioChunk]:
        return [c async for c in local_client.bistream(req, _burst_64())]

    local_chunks = asyncio.run(_run_local())
    assert len(local_chunks) == 64
    assert len(local_engine.bistream_texts[-1]) == 64
    assert local_engine.bistream_texts[-1][0] == "d0 "
    assert local_engine.bistream_texts[-1][-1] == "d63 "

    # 2. RayWorkerClient.bistream: 66 deltas + >0.6s consumer delay still delivers None EOF sentinel
    class _BoundedFakeRayQueue:
        def __init__(
            self, *, maxsize: int = 0, actor_options: dict[str, Any] | None = None
        ) -> None:
            self._q: asyncio.Queue[Any] = asyncio.Queue(maxsize=maxsize)
            self.shutdown_force: bool | None = None
            self.saw_eof = False

        async def put_async(self, item: Any) -> None:
            await self._q.put(item)
            if item is None:
                self.saw_eof = True

        async def get_async(self) -> Any:
            return await self._q.get()

        def shutdown(self, *, force: bool = False) -> None:
            self.shutdown_force = force

    created_q: list[_BoundedFakeRayQueue] = []

    def _make_q(*, maxsize: int = 0, actor_options: dict[str, Any] | None = None) -> Any:
        q = _BoundedFakeRayQueue(maxsize=maxsize, actor_options=actor_options)
        created_q.append(q)
        return q

    received_items: list[str] = []

    class _SlowConsumerHandle:
        app_name = "cosyvoice_serve_app"

        def options(self, *, stream: bool = False) -> Any:
            class _Stream:
                class _Bistream:
                    def remote(self, _req: Any, rq: _BoundedFakeRayQueue) -> Any:
                        class _Gen:
                            def cancel(self) -> None:
                                pass

                            def __aiter__(self) -> Any:
                                return self._iter()

                            async def _iter(self) -> Any:
                                # Delay > 0.5s (former put_async timeout) while queue is full
                                await asyncio.sleep(0.6)
                                while True:
                                    item = await rq.get_async()
                                    if item is None:
                                        break
                                    received_items.append(item)
                                yield AudioChunk(
                                    samples=make_sine_wave(duration_s=0.05, sample_rate=24000),
                                    sample_rate=24000,
                                    chunk_index=0,
                                    is_final=True,
                                )

                        return _Gen()

                bistream = _Bistream()

            return _Stream()

    async def _burst_64_ray() -> Any:
        for i in range(64):
            yield f"r{i}"

    ray_client = RayWorkerClient(_SlowConsumerHandle())

    async def _run_ray() -> list[AudioChunk]:
        with patch("ray.util.queue.Queue", side_effect=_make_q):
            return [c async for c in ray_client.bistream(req, _burst_64_ray())]

    ray_chunks = asyncio.run(_run_ray())
    assert len(ray_chunks) == 1
    assert len(received_items) == 64
    assert created_q[-1].saw_eof is True
    assert created_q[-1].shutdown_force is True

    # 3. RayWorkerClient.bistream: exception from handle.options() still shuts down RayQueue
    class _BrokenHandle:
        app_name = "cosyvoice_serve_app"

        def options(self, *, stream: bool = False) -> Any:
            raise RuntimeError("serve router unavailable")

    broken_client = RayWorkerClient(_BrokenHandle())

    async def _run_broken() -> None:
        with patch("ray.util.queue.Queue", side_effect=_make_q):
            async for _ in broken_client.bistream(req, _burst_64_ray()):
                pass

    with pytest.raises(RuntimeError, match="serve router unavailable"):
        asyncio.run(_run_broken())
    assert created_q[-1].shutdown_force is True
