"""Backend-agnostic WorkerClient protocol decoupling FastAPI Ingress from Ray Serve Worker."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator, Iterator
from typing import Any, Protocol, runtime_checkable

from cosyvoice_api.engine.protocol import AudioChunk, EngineInfo, SynthesisRequest, TTSEngine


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
                    fut = asyncio.run_coroutine_threadsafe(queue.put(("chunk", chunk)), loop)
                    fut.result()
            except BaseException as exc:
                asyncio.run_coroutine_threadsafe(queue.put(("error", exc)), loop).result()
            finally:
                asyncio.run_coroutine_threadsafe(queue.put(("done", None)), loop).result()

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
                    queue.get_nowait()
                await asyncio.shield(producer)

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
            try:
                async for text_delta in text_chunks:
                    if stop_event.is_set():
                        break
                    await in_queue.put(text_delta)
            finally:
                await in_queue.put(None)

        def _sync_text_iter() -> Iterator[str]:
            while not stop_event.is_set():
                item = asyncio.run_coroutine_threadsafe(in_queue.get(), loop).result()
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
                    asyncio.run_coroutine_threadsafe(out_queue.put(("chunk", chunk)), loop).result()
            except BaseException as exc:
                asyncio.run_coroutine_threadsafe(out_queue.put(("error", exc)), loop).result()
            finally:
                asyncio.run_coroutine_threadsafe(out_queue.put(("done", None)), loop).result()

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
                pump_task.cancel()
                with contextlib.suppress(asyncio.QueueFull):
                    in_queue.put_nowait(None)
                while not out_queue.empty():
                    out_queue.get_nowait()
                await asyncio.gather(pump_task, producer, return_exceptions=True)


class RayWorkerClient:
    """WorkerClient bridging Ray Serve Ingress to the decoupled GPU CosyVoiceWorker deployment."""

    def __init__(self, handle: Any, *, worker_min_replicas: int = 1) -> None:
        self._handle = handle
        self._worker_min_replicas = worker_min_replicas

    async def health(self) -> dict[str, Any]:
        # When scale-to-zero is enabled, avoid triggering a cold start on every /v1/ready probe
        # unless the caller explicitly queries active replicas or handles are already warm.
        if self._worker_min_replicas == 0:
            try:
                status = await asyncio.wait_for(self._handle.health.remote(), timeout=2.0)
                return dict(status)
            except TimeoutError:
                return {
                    "ready": True,
                    "state": "scaled_to_zero",
                    "device": "autoscale",
                    "model_variant": "lazy",
                    "precision": "auto",
                }
        return dict(await self._handle.health.remote())

    async def info(self) -> EngineInfo:
        result: EngineInfo = await self._handle.info.remote()
        return result

    async def evict_voice_cache(self, voice_id: str) -> int:
        evicted: int = await self._handle.evict_voice_cache.remote(voice_id)
        return evicted

    async def synthesize_stream(self, request: SynthesisRequest) -> AsyncIterator[AudioChunk]:
        stream_handle = self._handle.options(stream=True)
        response_gen = stream_handle.synthesize_stream.remote(request)
        async for chunk in response_gen:
            yield chunk

    async def bistream(
        self,
        request: SynthesisRequest,
        text_chunks: AsyncIterator[str],
    ) -> AsyncIterator[AudioChunk]:
        from ray.util.queue import Queue as RayQueue

        ray_queue = RayQueue(maxsize=64)

        async def _pump_text() -> None:
            try:
                async for text_delta in text_chunks:
                    await ray_queue.put_async(text_delta)
            finally:
                await ray_queue.put_async(None)

        pump_task = asyncio.create_task(_pump_text())
        stream_handle = self._handle.options(stream=True)
        response_gen = stream_handle.bistream.remote(request, ray_queue)
        try:
            async for chunk in response_gen:
                yield chunk
        finally:
            pump_task.cancel()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(ray_queue.put_async(None), timeout=1.0)
            await asyncio.gather(pump_task, return_exceptions=True)
            with contextlib.suppress(Exception):
                ray_queue.shutdown(force=True)
