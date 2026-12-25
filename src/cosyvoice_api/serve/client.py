"""Backend-agnostic WorkerClient protocol decoupling FastAPI Ingress from Ray Serve Worker."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any, Protocol, runtime_checkable

from cosyvoice_api.config import Settings
from cosyvoice_api.engine.protocol import AudioChunk, EngineInfo, SynthesisRequest, TTSEngine


def _put_threadsafe(
    loop: asyncio.AbstractEventLoop,
    queue: asyncio.Queue[tuple[str, Any]],
    item: tuple[str, Any],
    stop_event: threading.Event,
    *,
    force: bool = False,
) -> bool:
    while not loop.is_closed():
        if not force and stop_event.is_set():
            return False
        try:
            fut = asyncio.run_coroutine_threadsafe(
                asyncio.wait_for(queue.put(item), timeout=0.25),
                loop,
            )
            fut.result()
            return True
        except TimeoutError:
            if stop_event.is_set():
                return False
        except BaseException:
            return False
    return False


async def _await_producer_uninterruptible(producer: asyncio.Task[None]) -> None:
    cancelled: asyncio.CancelledError | None = None
    while not producer.done():
        try:
            await asyncio.shield(producer)
        except asyncio.CancelledError as exc:
            cancelled = exc
        except BaseException:
            break
    if cancelled is not None:
        raise cancelled


def _drain_and_put_sentinel(queue: asyncio.Queue[str | None]) -> None:
    """Guarantee a non-blocking None sentinel can be enqueued even when the queue is full."""
    while not queue.empty():
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
    with contextlib.suppress(asyncio.QueueFull):
        queue.put_nowait(None)


@runtime_checkable
class WorkerClient(Protocol):
    """Async interface used by FastAPI routes to invoke the TTS inference worker."""

    async def health(self) -> dict[str, Any]: ...

    async def info(self) -> EngineInfo: ...

    async def evict_voice_cache(self, voice_id: str) -> int: ...

    def synthesize_stream(self, request: SynthesisRequest) -> AsyncIterator[AudioChunk]: ...

    def bistream(
        self,
        request: SynthesisRequest,
        text_chunks: AsyncIterator[str],
    ) -> AsyncIterator[AudioChunk]: ...


class LocalWorkerClient:
    """In-process WorkerClient for standalone ASGI execution and fast unit/integration tests."""

    def __init__(self, engine: TTSEngine) -> None:
        self._engine = engine
        self._lock = asyncio.Lock()

    async def health(self) -> dict[str, Any]:
        info = self._engine.info()
        return {
            "ready": info.loaded,
            "state": "healthy" if info.loaded else "unhealthy",
            "device": info.device,
            "model_variant": info.model_variant,
            "precision": info.precision,
        }

    async def info(self) -> EngineInfo:
        return self._engine.info()

    async def evict_voice_cache(self, voice_id: str) -> int:
        return self._engine.evict_voice_cache(voice_id)

    async def synthesize_stream(self, request: SynthesisRequest) -> AsyncIterator[AudioChunk]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=8)
        stop_event = threading.Event()

        def _produce() -> None:
            try:
                for chunk in self._engine.stream_synthesize(request, stop_event=stop_event):
                    if stop_event.is_set():
                        break
                    if not _put_threadsafe(loop, queue, ("chunk", chunk), stop_event):
                        break
            except BaseException as exc:
                _put_threadsafe(loop, queue, ("error", exc), stop_event, force=True)
            finally:
                _put_threadsafe(loop, queue, ("done", None), stop_event, force=True)

        async with self._lock:
            producer = asyncio.create_task(asyncio.to_thread(_produce))
            try:
                while True:
                    kind, payload = await queue.get()
                    if kind == "done":
                        break
                    if kind == "error":
                        raise payload
                    yield payload
            finally:
                stop_event.set()
                while not queue.empty():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        queue.get_nowait()
                await _await_producer_uninterruptible(producer)

    async def bistream(
        self,
        request: SynthesisRequest,
        text_chunks: AsyncIterator[str],
    ) -> AsyncIterator[AudioChunk]:
        loop = asyncio.get_running_loop()
        in_queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=64)
        out_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=8)
        stop_event = threading.Event()

        async def _pump_text() -> None:
            sentinel_sent = False
            try:
                async for text_delta in text_chunks:
                    if stop_event.is_set():
                        return
                    await in_queue.put(text_delta)
                if not stop_event.is_set():
                    await in_queue.put(None)
                    sentinel_sent = True
            except asyncio.CancelledError:
                raise
            finally:
                if not sentinel_sent:
                    _drain_and_put_sentinel(in_queue)

        def _sync_text_iter() -> Iterator[str]:
            while not stop_event.is_set() and not loop.is_closed():
                try:
                    item = asyncio.run_coroutine_threadsafe(
                        asyncio.wait_for(in_queue.get(), timeout=0.25),
                        loop,
                    ).result()
                except TimeoutError:
                    continue
                except BaseException:
                    break
                if item is None:
                    break
                yield item

        def _produce() -> None:
            try:
                for chunk in self._engine.stream_bistream(
                    request, _sync_text_iter(), stop_event=stop_event
                ):
                    if stop_event.is_set():
                        break
                    if not _put_threadsafe(loop, out_queue, ("chunk", chunk), stop_event):
                        break
            except BaseException as exc:
                _put_threadsafe(loop, out_queue, ("error", exc), stop_event, force=True)
            finally:
                _put_threadsafe(loop, out_queue, ("done", None), stop_event, force=True)

        async with self._lock:
            pump_task = asyncio.create_task(_pump_text())
            producer = asyncio.create_task(asyncio.to_thread(_produce))
            try:
                while True:
                    kind, payload = await out_queue.get()
                    if kind == "done":
                        break
                    if kind == "error":
                        raise payload
                    yield payload
            finally:
                stop_event.set()
                try:
                    if not pump_task.done():
                        pump_task.cancel()
                    _drain_and_put_sentinel(in_queue)
                    while not out_queue.empty():
                        with contextlib.suppress(asyncio.QueueEmpty):
                            out_queue.get_nowait()
                    done, _ = await asyncio.wait({pump_task}, timeout=1.0)
                    if pump_task in done and not pump_task.cancelled():
                        with contextlib.suppress(Exception):
                            pump_task.exception()
                finally:
                    await _await_producer_uninterruptible(producer)


class RayWorkerClient:
    """WorkerClient bridging Ray Serve Ingress to the decoupled GPU CosyVoiceWorker deployment."""

    def __init__(
        self,
        handle: Any,
        *,
        settings: Settings | None = None,
        worker_min_replicas: int | None = None,
        worker_deployment_name: str = "CosyVoiceWorker",
        status_cache_ttl_s: float = 1.0,
    ) -> None:
        self._handle = handle
        self._settings = settings or Settings()
        self._worker_min_replicas = (
            self._settings.worker.min_replicas
            if worker_min_replicas is None
            else worker_min_replicas
        )
        self._worker_deployment_name = worker_deployment_name
        self._status_cache_ttl_s = status_cache_ttl_s
        self._cached_worker_state: tuple[float, tuple[str, int] | None] = (0.0, None)

    def _query_worker_deployment_status(self) -> tuple[str, int] | None:
        """Inspect Ray Serve's control plane for CosyVoiceWorker replica count without waking it.

        Returns ``(deployment_status_str, running_replica_count)`` or ``None`` if unavailable.
        """
        now = time.monotonic()
        cached_at, cached_val = self._cached_worker_state
        if now - cached_at < self._status_cache_ttl_s:
            return cached_val

        result: tuple[str, int] | None = None
        try:
            from ray import serve

            serve_status = serve.status()
            target_app = getattr(self._handle, "app_name", None)
            apps = serve_status.applications
            candidates = (
                [apps[target_app]]
                if isinstance(target_app, str) and target_app in apps
                else list(apps.values())
            )
            for app_status in candidates:
                dep = app_status.deployments.get(self._worker_deployment_name)
                if dep is not None:
                    status_name = str(getattr(dep.status, "value", dep.status)).upper()
                    replica_states = dep.replica_states or {}
                    running = sum(
                        int(count)
                        for state_key, count in replica_states.items()
                        if str(getattr(state_key, "value", state_key)).upper() == "RUNNING"
                    )
                    result = (status_name, running)
                    break
        except Exception:
            result = None

        self._cached_worker_state = (now, result)
        return result

    def _is_scaled_to_zero(self) -> bool:
        dep_info = self._query_worker_deployment_status()
        if dep_info is not None:
            status_name, running = dep_info
            # When control plane reports 0 running replicas and healthy/downscaling status,
            # the worker is cleanly scaled to zero (even if configured via serve_config.yaml).
            return running == 0 and status_name in {"HEALTHY", "DOWNSCALING"}
        return False

    def _scaled_to_zero_info(self) -> EngineInfo:
        return EngineInfo(
            engine_name="cosyvoice3-native",
            model_family="cosyvoice3",
            model_id=self._settings.model.model_id,
            model_variant=self._settings.model.llm_variant,
            model_dir=str(self._settings.model_dir),
            device="scaled_to_zero",
            precision=self._settings.model.precision,
            sample_rate=self._settings.audio.sample_rate,
            loaded=False,
            speaker_cache_entries=0,
            speaker_cache_maxsize=self._settings.model.speaker_cache_size,
            speaker_cache_hits=0,
            speaker_cache_misses=0,
            extra={
                "checkpoint_filename": self._settings.model.checkpoint_filename,
                "model_source": self._settings.model.model_source,
                "compile_mode": self._settings.model.compile_mode,
                "scaled_to_zero": True,
            },
        )

    async def health(self) -> dict[str, Any]:
        # Check Serve control plane first so /v1/ready NEVER wakes a scaled-to-zero GPU worker.
        dep_info = await asyncio.to_thread(self._query_worker_deployment_status)
        if dep_info is not None:
            status_name, running = dep_info
            if running == 0:
                if status_name in {"HEALTHY", "DOWNSCALING"}:
                    return {
                        "ready": True,
                        "state": "scaled_to_zero",
                        "device": "autoscale",
                        "model_variant": self._settings.model.llm_variant,
                        "precision": self._settings.model.precision,
                    }
                return {
                    "ready": False,
                    "state": "unhealthy",
                    "device": "unknown",
                    "model_variant": self._settings.model.llm_variant,
                    "precision": self._settings.model.precision,
                }

        resp = self._handle.health.remote()
        try:
            status = await asyncio.wait_for(resp, timeout=5.0)
            return dict(status)
        except TimeoutError:
            with contextlib.suppress(Exception):
                resp.cancel()
            return {
                "ready": False,
                "state": "unhealthy",
                "device": "unknown",
                "model_variant": self._settings.model.llm_variant,
                "precision": self._settings.model.precision,
            }

    async def info(self) -> EngineInfo:
        if await asyncio.to_thread(self._is_scaled_to_zero):
            return self._scaled_to_zero_info()
        resp = self._handle.info.remote()
        try:
            result: EngineInfo = await asyncio.wait_for(resp, timeout=10.0)
            return result
        except TimeoutError:
            with contextlib.suppress(Exception):
                resp.cancel()
            raise

    async def evict_voice_cache(self, voice_id: str) -> int:
        if await asyncio.to_thread(self._is_scaled_to_zero):
            return 0
        resp = self._handle.evict_voice_cache.remote(voice_id)
        try:
            evicted: int = await asyncio.wait_for(resp, timeout=5.0)
            return evicted
        except TimeoutError:
            with contextlib.suppress(Exception):
                resp.cancel()
            return 0

    async def synthesize_stream(self, request: SynthesisRequest) -> AsyncIterator[AudioChunk]:
        stream_handle = self._handle.options(stream=True)
        response_gen = stream_handle.synthesize_stream.remote(request)
        try:
            async for chunk in response_gen:
                yield chunk
        finally:
            with contextlib.suppress(Exception):
                response_gen.cancel()

    async def bistream(
        self,
        request: SynthesisRequest,
        text_chunks: AsyncIterator[str],
    ) -> AsyncIterator[AudioChunk]:
        from ray.util.queue import Queue as RayQueue

        # Reserve 0 cluster CPUs for lightweight text transport queue actors so concurrent WS
        # sessions cannot starve CPU slots or deadlock worker autoscaling.
        ray_queue = RayQueue(maxsize=64, actor_options={"num_cpus": 0})
        stop_pumping = asyncio.Event()
        pump_task: asyncio.Task[None] | None = None
        response_gen: Any = None

        async def _pump_text() -> None:
            sentinel_sent = False
            try:
                async for text_delta in text_chunks:
                    if stop_pumping.is_set():
                        return
                    await ray_queue.put_async(text_delta)
                if not stop_pumping.is_set():
                    await ray_queue.put_async(None)
                    sentinel_sent = True
            except asyncio.CancelledError:
                raise
            finally:
                if not sentinel_sent and not stop_pumping.is_set():
                    with contextlib.suppress(Exception, asyncio.CancelledError):
                        await asyncio.wait_for(ray_queue.put_async(None), timeout=0.5)

        try:
            stream_handle = self._handle.options(stream=True)
            response_gen = stream_handle.bistream.remote(request, ray_queue)
            pump_task = asyncio.create_task(_pump_text())
            async for chunk in response_gen:
                yield chunk
        finally:
            stop_pumping.set()
            try:
                if response_gen is not None:
                    with contextlib.suppress(Exception):
                        response_gen.cancel()
                if pump_task is not None:
                    if not pump_task.done():
                        pump_task.cancel()
                    done, _ = await asyncio.wait({pump_task}, timeout=1.0)
                    if pump_task in done and not pump_task.cancelled():
                        with contextlib.suppress(Exception):
                            pump_task.exception()
            finally:
                with contextlib.suppress(Exception):
                    ray_queue.shutdown(force=True)
