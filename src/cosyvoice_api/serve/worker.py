"""Ray Serve GPU/CPU inference worker deployment (CosyVoiceWorker)."""

from __future__ import annotations

import asyncio
import contextlib
import os
import queue as stdlib_queue
import threading
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import ray
import structlog
from ray import serve
from ray.util.queue import Empty as RayQueueEmpty

from cosyvoice_api.config import Settings
from cosyvoice_api.engine.protocol import AudioChunk, EngineInfo, SynthesisRequest, TTSEngine
from cosyvoice_api.observability import configure_logging

logger = structlog.get_logger(__name__)

BISTREAM_TEXT_IDLE_TIMEOUT_S = 60.0


def _put_threadsafe(
    loop: asyncio.AbstractEventLoop,
    queue: asyncio.Queue[tuple[str, Any]],
    item: tuple[str, Any],
    stop_event: threading.Event,
    *,
    force: bool = False,
) -> bool:
    """Push an item from a worker thread to an asyncio.Queue without hanging on cancellation."""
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
    """Wait until the GPU producer thread completes before releasing ``_inference_lock``."""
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


def build_worker_actor_options(settings: Settings) -> dict[str, Any]:
    """Compute Ray actor resource allocation for CosyVoiceWorker replicas.

    When Ray is initialized, consults ``ray.cluster_resources()`` rather than driver-local
    ``torch.cuda.is_available()`` so CPU-only head nodes deploy GPU workers properly onto
    GPU worker nodes. Before Ray is initialized (e.g. ``serve deploy`` graph construction),
    preserves ``settings.worker.num_gpus`` whenever ``RAY_ADDRESS`` is configured or
    ``num_gpus`` was explicitly set, falling back to local CUDA detection only for default
    unconfigured local runs.
    """
    options: dict[str, Any] = {"num_cpus": settings.worker.num_cpus}
    if settings.worker.num_gpus <= 0:
        return options

    if ray.is_initialized():
        cluster_gpus = float(ray.cluster_resources().get("GPU", 0.0))
        if cluster_gpus > 0.0:
            options["num_gpus"] = settings.worker.num_gpus
        return options

    if os.environ.get("RAY_ADDRESS") or "num_gpus" in settings.worker.model_fields_set:
        options["num_gpus"] = settings.worker.num_gpus
        return options

    try:
        import torch

        if torch.cuda.is_available():
            options["num_gpus"] = settings.worker.num_gpus
    except Exception:
        pass
    return options


class CosyVoiceWorkerImpl:
    """Core inference worker logic wrapped by Ray Serve's ``@serve.deployment``."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        settings_overrides: dict[str, Any] | None = None,
        engine: TTSEngine | None = None,
        auto_load: bool = True,
    ) -> None:
        if settings is not None:
            self.settings = settings
        elif settings_overrides:
            self.settings = Settings.model_validate(settings_overrides)
        else:
            self.settings = Settings()
        self.settings.ensure_runtime_dirs(include_models=True, include_voices=False)
        configure_logging(self.settings)

        self._inference_lock = asyncio.Lock()
        self._unhealthy_reason: str | None = None

        if engine is not None:
            self.engine: TTSEngine = engine
        else:
            from cosyvoice_api.engine.cosyvoice3_engine import CosyVoice3Engine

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
        if isinstance(cache_size, int) and not isinstance(cache_size, bool) and cache_size >= 1:
            self.engine.resize_speaker_cache(cache_size)
            logger.info("worker_speaker_cache_resized", maxsize=cache_size)

    async def synthesize_stream(self, request: SynthesisRequest) -> AsyncIterator[AudioChunk]:
        """Run synthesis off the event loop and yield float32 AudioChunks."""
        loop = asyncio.get_running_loop()
        out_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=8)
        stop_event = threading.Event()

        def _produce() -> None:
            try:
                for chunk in self.engine.stream_synthesize(request, stop_event=stop_event):
                    if stop_event.is_set():
                        break
                    if not _put_threadsafe(loop, out_queue, ("chunk", chunk), stop_event):
                        break
            except BaseException as exc:
                _put_threadsafe(loop, out_queue, ("error", exc), stop_event, force=True)
            finally:
                _put_threadsafe(loop, out_queue, ("done", None), stop_event, force=True)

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
                    with contextlib.suppress(asyncio.QueueEmpty):
                        out_queue.get_nowait()
                await _await_producer_uninterruptible(producer)

    async def bistream(
        self,
        request: SynthesisRequest,
        text_queue: Any,
        *,
        idle_timeout_s: float = BISTREAM_TEXT_IDLE_TIMEOUT_S,
    ) -> AsyncIterator[AudioChunk]:
        """Consume incremental text deltas from a RayQueue and stream audio chunks back."""
        loop = asyncio.get_running_loop()
        out_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=8)
        stop_event = threading.Event()

        def _text_iter() -> Iterator[str]:
            last_activity = time.monotonic()
            while not stop_event.is_set():
                try:
                    item = text_queue.get(block=True, timeout=0.5)
                except stdlib_queue.Empty, RayQueueEmpty:
                    if time.monotonic() - last_activity >= idle_timeout_s:
                        logger.warning(
                            "worker_bistream_text_idle_timeout",
                            request_id=request.request_id,
                            timeout_s=idle_timeout_s,
                        )
                        break
                    continue
                except Exception:
                    break
                last_activity = time.monotonic()
                if item is None:
                    break
                if isinstance(item, str) and item:
                    yield item
                    last_activity = time.monotonic()

        def _produce() -> None:
            try:
                for chunk in self.engine.stream_bistream(
                    request, _text_iter(), stop_event=stop_event
                ):
                    if stop_event.is_set():
                        break
                    if not _put_threadsafe(loop, out_queue, ("chunk", chunk), stop_event):
                        break
            except BaseException as exc:
                _put_threadsafe(loop, out_queue, ("error", exc), stop_event, force=True)
            finally:
                _put_threadsafe(loop, out_queue, ("done", None), stop_event, force=True)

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
                    with contextlib.suppress(asyncio.QueueEmpty):
                        out_queue.get_nowait()
                await _await_producer_uninterruptible(producer)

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
