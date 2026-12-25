"""Ray Serve GPU/CPU inference worker deployment (CosyVoiceWorker)."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator, Iterator
from typing import Any

import structlog
import torch
from ray import serve

from cosyvoice_api.config import Settings
from cosyvoice_api.engine.cosyvoice3_engine import CosyVoice3Engine
from cosyvoice_api.engine.protocol import AudioChunk, EngineInfo, SynthesisRequest, TTSEngine
from cosyvoice_api.observability import configure_logging

logger = structlog.get_logger(__name__)


def build_worker_actor_options(settings: Settings) -> dict[str, Any]:
    """Compute Ray actor resource allocation for CosyVoiceWorker replicas."""
    options: dict[str, Any] = {"num_cpus": settings.worker.num_cpus}
    if torch.cuda.is_available() and settings.worker.num_gpus > 0:
        options["num_gpus"] = settings.worker.num_gpus
    return options


class CosyVoiceWorkerImpl:
    """Core inference worker logic wrapped by Ray Serve's ``@serve.deployment``."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        engine: TTSEngine | None = None,
        auto_load: bool = True,
    ) -> None:
        self.settings = settings or Settings()
        self.settings.ensure_runtime_dirs()
        configure_logging(self.settings)

        self._inference_lock = asyncio.Lock()
        self._unhealthy_reason: str | None = None

        if engine is not None:
            self.engine: TTSEngine = engine
        else:
            self.engine = CosyVoice3Engine(self.settings)
            if auto_load:
                try:
                    self.engine.load()
                except Exception as exc:
                    self._unhealthy_reason = str(exc)
                    logger.error("worker_model_load_failed", error=str(exc), exc_info=True)
                    raise

    def check_health(self) -> None:
        """Ray Serve native replica health check; raises if worker is unhealthy."""
        if self._unhealthy_reason is not None:
            raise RuntimeError(f"CosyVoiceWorker unhealthy: {self._unhealthy_reason}")
        if not self.engine.is_loaded:
            raise RuntimeError("CosyVoiceWorker model is not loaded.")

    async def health(self) -> dict[str, Any]:
        info = self.engine.info()
        return {
            "ready": info.loaded and self._unhealthy_reason is None,
            "state": "healthy" if (info.loaded and self._unhealthy_reason is None) else "unhealthy",
            "device": info.device,
            "model_variant": info.model_variant,
            "precision": info.precision,
        }

    async def info(self) -> EngineInfo:
        return self.engine.info()

    async def evict_voice_cache(self, voice_id: str) -> int:
        return self.engine.evict_voice_cache(voice_id)

    async def reconfigure(self, user_config: dict[str, Any] | None) -> None:
        if not user_config:
            return
        cache_size = user_config.get("speaker_cache_size")
        if (
            isinstance(cache_size, int)
            and cache_size >= 1
            and isinstance(self.engine, CosyVoice3Engine)
        ):
            self.engine.resize_speaker_cache(cache_size)
            logger.info("worker_speaker_cache_resized", maxsize=cache_size)

    async def synthesize_stream(self, request: SynthesisRequest) -> AsyncIterator[AudioChunk]:
        """Run synthesis off the event loop and yield normalized float32 AudioChunks."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=8)
        stop_event = threading.Event()

        def _produce() -> None:
            try:
                for chunk in self.engine.stream_synthesize(request, stop_event=stop_event):
                    if stop_event.is_set():
                        break
                    asyncio.run_coroutine_threadsafe(queue.put(("chunk", chunk)), loop).result()
            except BaseException as exc:
                asyncio.run_coroutine_threadsafe(queue.put(("error", exc)), loop).result()
            finally:
                asyncio.run_coroutine_threadsafe(queue.put(("done", None)), loop).result()

        async with self._inference_lock:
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
        text_queue: Any,
    ) -> AsyncIterator[AudioChunk]:
        """Consume incremental text deltas from a RayQueue and stream audio chunks back."""
        loop = asyncio.get_running_loop()
        out_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=8)
        stop_event = threading.Event()

        def _text_iter() -> Iterator[str]:
            while not stop_event.is_set():
                try:
                    item = text_queue.get(block=True, timeout=0.5)
                except Exception as exc:
                    if exc.__class__.__name__ == "Empty":
                        continue
                    break
                if item is None:
                    break
                if isinstance(item, str) and item:
                    yield item

        def _produce() -> None:
            try:
                for chunk in self.engine.stream_bistream(
                    request, _text_iter(), stop_event=stop_event
                ):
                    if stop_event.is_set():
                        break
                    asyncio.run_coroutine_threadsafe(out_queue.put(("chunk", chunk)), loop).result()
            except BaseException as exc:
                asyncio.run_coroutine_threadsafe(out_queue.put(("error", exc)), loop).result()
            finally:
                asyncio.run_coroutine_threadsafe(out_queue.put(("done", None)), loop).result()

        async with self._inference_lock:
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
                while not out_queue.empty():
                    out_queue.get_nowait()
                await asyncio.shield(producer)

    def cleanup(self) -> None:
        self.engine.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.cleanup()


def create_worker_deployment(settings: Settings | None = None) -> Any:
    """Create a configured Ray Serve ``CosyVoiceWorker`` deployment."""
    resolved = settings or Settings()
    return serve.deployment(
        name="CosyVoiceWorker",
        autoscaling_config=resolved.worker.to_autoscaling_config(),
        ray_actor_options=build_worker_actor_options(resolved),
        health_check_period_s=resolved.worker.health_check_period_s,
        health_check_timeout_s=resolved.worker.health_check_timeout_s,
        max_ongoing_requests=resolved.worker.max_ongoing_requests,
        max_queued_requests=resolved.worker.max_queued_requests,
        graceful_shutdown_timeout_s=resolved.worker.graceful_shutdown_timeout_s,
        graceful_shutdown_wait_loop_s=resolved.worker.graceful_shutdown_wait_loop_s,
        user_config=resolved.to_worker_user_config(),
    )(CosyVoiceWorkerImpl)
