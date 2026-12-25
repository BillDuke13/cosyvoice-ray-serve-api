"""Bidirectional real-time streaming WebSocket route (WS /v1/audio/speech/stream)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import structlog
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from cosyvoice_api.api.auth import verify_websocket_auth, verify_websocket_origin
from cosyvoice_api.api.prompts import format_bistream_prompt
from cosyvoice_api.api.schemas import WebSocketStartConfig
from cosyvoice_api.api.streaming import (
    classify_worker_error,
    make_inline_reference,
    output_sample_rate_for_format,
)
from cosyvoice_api.audio.decoder import (
    AudioPayloadTooLargeError,
    AudioProcessingError,
    decode_base64_audio,
)
from cosyvoice_api.audio.encoder import StreamingAudioEncoder
from cosyvoice_api.config import Settings
from cosyvoice_api.engine.protocol import SynthesisMode, SynthesisRequest
from cosyvoice_api.observability import (
    ACTIVE_STREAMS,
    AUDIO_DURATION_SECONDS,
    REQUEST_DURATION_SECONDS,
    REQUESTS_TOTAL,
    RTF_HISTOGRAM,
    TTFB_SECONDS,
)
from cosyvoice_api.serve.client import WorkerClient
from cosyvoice_api.voices.store import InvalidVoiceIdError, VoiceNotFoundError, VoiceStore

logger = structlog.get_logger(__name__)

WS_START_TIMEOUT_S = 15.0
WS_IDLE_TIMEOUT_S = 60.0
WS_MAX_DELTA_CHARS = 2000
WS_MAX_TOTAL_CHARS = 20_000


def _drain_and_put_none(queue: asyncio.Queue[str | None]) -> None:
    while not queue.empty():
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
    with contextlib.suppress(asyncio.QueueFull):
        queue.put_nowait(None)


async def _send_ws_json(
    websocket: WebSocket,
    send_lock: asyncio.Lock,
    payload: dict[str, Any],
) -> None:
    async with send_lock:
        await websocket.send_json(payload)


async def _send_ws_bytes(
    websocket: WebSocket,
    send_lock: asyncio.Lock,
    data: bytes,
) -> None:
    async with send_lock:
        await websocket.send_bytes(data)


async def _send_ws_error(
    websocket: WebSocket,
    send_lock: asyncio.Lock,
    message: str,
    err_type: str = "invalid_request_error",
) -> None:
    with contextlib.suppress(Exception):
        await _send_ws_json(
            websocket,
            send_lock,
            {"type": "error", "error": {"message": message, "type": err_type}},
        )


def build_websocket_router(
    *,
    worker: WorkerClient,
    voice_store: VoiceStore,
    settings: Settings,
) -> APIRouter:
    router = APIRouter(prefix="/v1", tags=["Realtime Streaming"])

    @router.websocket("/audio/speech/stream")
    async def speech_bistream(websocket: WebSocket) -> None:
        if not verify_websocket_origin(websocket, settings.cors_origins_list):
            await websocket.close(code=4403, reason="Forbidden origin")
            return

        authorized, accepted_subprotocol = verify_websocket_auth(websocket, settings.api_keys_set)
        if not authorized:
            await websocket.close(code=4401, reason="Unauthorized")
            return

        await websocket.accept(subprotocol=accepted_subprotocol)
        send_lock = asyncio.Lock()
        session_id = uuid.uuid4().hex
        started = time.perf_counter()

        try:
            init_raw = await asyncio.wait_for(websocket.receive_json(), timeout=WS_START_TIMEOUT_S)
        except WebSocketDisconnect:
            return
        except TimeoutError:
            await _send_ws_error(websocket, send_lock, "Timed out waiting for 'session.start'.")
            await websocket.close(code=1008)
            return
        except Exception:
            await _send_ws_error(websocket, send_lock, "Expected JSON 'session.start' frame.")
            await websocket.close(code=1003)
            return

        try:
            cfg = WebSocketStartConfig.model_validate(init_raw)
        except ValidationError as exc:
            await _send_ws_error(
                websocket,
                send_lock,
                f"Invalid session.start payload: {exc.errors(include_input=False)}",
            )
            await websocket.close(code=1003)
            return

        ref_text = cfg.ref_text.strip() if cfg.ref_text else None
        if cfg.ref_audio is not None:
            try:
                raw_audio = await asyncio.to_thread(
                    decode_base64_audio,
                    cfg.ref_audio,
                    max_bytes=settings.audio.max_reference_audio_bytes,
                )
            except AudioPayloadTooLargeError as exc:
                await _send_ws_error(websocket, send_lock, str(exc), err_type="payload_too_large")
                await websocket.close(code=1009)
                return
            except AudioProcessingError as exc:
                await _send_ws_error(websocket, send_lock, str(exc))
                await websocket.close(code=1003)
                return
            reference = await asyncio.to_thread(
                make_inline_reference, raw_audio, prompt_text=ref_text
            )
        else:
            try:
                record, reference = await asyncio.to_thread(
                    voice_store.resolve_reference, cfg.voice
                )
            except (InvalidVoiceIdError, VoiceNotFoundError) as exc:
                await _send_ws_error(websocket, send_lock, str(exc))
                await websocket.close(code=1003)
                return
            if ref_text is None and record.reference_text:
                ref_text = record.reference_text

        prompt_text = format_bistream_prompt(
            reference_text=ref_text,
            instruction=cfg.instructions,
        )
        synth_req = SynthesisRequest(
            mode=SynthesisMode.BISTREAM,
            reference=reference,
            prompt_text=prompt_text,
            instruction=cfg.instructions,
            speed=cfg.speed,
            stream=True,
            seed=cfg.seed,
            request_id=session_id,
        )

        reported_sr = output_sample_rate_for_format(cfg.response_format, settings.audio.sample_rate)
        await _send_ws_json(
            websocket,
            send_lock,
            {
                "type": "session.started",
                "session_id": session_id,
                "sample_rate": reported_sr,
                "response_format": cfg.response_format.value,
                "encoding": cfg.encoding,
            },
        )

        text_queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=64)
        cancel_event = asyncio.Event()
        consumer_task_holder: list[asyncio.Task[None]] = []

        async def _text_iter() -> AsyncIterator[str]:
            while not cancel_event.is_set():
                item = await text_queue.get()
                if item is None:
                    break
                yield item

        def _trigger_cancel() -> None:
            cancel_event.set()
            _drain_and_put_none(text_queue)
            if consumer_task_holder:
                consumer_task_holder[0].cancel()

        async def _read_client_frames() -> None:
            text_finished = False
            total_chars = 0
            try:
                while not cancel_event.is_set():
                    try:
                        frame: Any = await asyncio.wait_for(
                            websocket.receive_json(),
                            timeout=WS_IDLE_TIMEOUT_S,
                        )
                    except TimeoutError:
                        if text_finished:
                            # Waiting for playback to finish; keep listening for cancel/disconnect.
                            continue
                        await _send_ws_error(
                            websocket, send_lock, "WebSocket text stream timed out."
                        )
                        _trigger_cancel()
                        break

                    if not isinstance(frame, dict):
                        await _send_ws_error(
                            websocket, send_lock, "Client frame must be a JSON object."
                        )
                        continue

                    msg_type = frame.get("type")
                    if msg_type == "text.delta":
                        if text_finished:
                            await _send_ws_error(
                                websocket,
                                send_lock,
                                "Cannot send 'text.delta' after 'text.done'.",
                            )
                            continue
                        delta = frame.get("text", "")
                        if not isinstance(delta, str):
                            await _send_ws_error(websocket, send_lock, "'text' must be a string.")
                            continue
                        if not delta:
                            continue
                        if len(delta) > WS_MAX_DELTA_CHARS:
                            await _send_ws_error(
                                websocket,
                                send_lock,
                                f"Text delta exceeds max length ({WS_MAX_DELTA_CHARS} chars).",
                            )
                            _trigger_cancel()
                            break
                        total_chars += len(delta)
                        if total_chars > WS_MAX_TOTAL_CHARS:
                            await _send_ws_error(
                                websocket,
                                send_lock,
                                f"Session text exceeds max length ({WS_MAX_TOTAL_CHARS} chars).",
                            )
                            _trigger_cancel()
                            break
                        await text_queue.put(delta)
                    elif msg_type == "text.done":
                        if not text_finished:
                            text_finished = True
                            await text_queue.put(None)
                        # Keep listening for session.cancel / disconnect while audio streams out.
                    elif msg_type == "session.cancel":
                        _trigger_cancel()
                        break
                    else:
                        await _send_ws_error(
                            websocket, send_lock, f"Unknown frame type: {msg_type!r}"
                        )
            except WebSocketDisconnect:
                _trigger_cancel()
            except asyncio.CancelledError:
                raise
            except Exception:
                _trigger_cancel()
                await _send_ws_error(websocket, send_lock, "Invalid client JSON frame.")
            finally:
                if cancel_event.is_set():
                    _drain_and_put_none(text_queue)
                elif not text_finished:
                    try:
                        await asyncio.wait_for(text_queue.put(None), timeout=1.0)
                    except TimeoutError:
                        _drain_and_put_none(text_queue)

        ACTIVE_STREAMS.inc()
        encoder: StreamingAudioEncoder | None = None
        total_samples = 0
        sample_rate = settings.audio.sample_rate
        ttfb_s: float | None = None
        status_label = "200"

        async def _consume_audio() -> None:
            nonlocal encoder, total_samples, sample_rate, ttfb_s
            async for chunk in worker.bistream(synth_req, _text_iter()):
                if cancel_event.is_set():
                    break
                sample_rate = chunk.sample_rate
                if encoder is None:
                    encoder = StreamingAudioEncoder(
                        cfg.response_format,
                        sample_rate=sample_rate,
                        streaming=True,
                        mp3_bitrate=settings.audio.mp3_bitrate,
                        opus_bitrate=settings.audio.opus_bitrate,
                        aac_bitrate=settings.audio.aac_bitrate,
                    )

                encoded = await asyncio.to_thread(encoder.encode_chunk, chunk.samples)
                total_samples += int(chunk.samples.size)

                if ttfb_s is None:
                    ttfb_s = time.perf_counter() - started
                    TTFB_SECONDS.labels(SynthesisMode.BISTREAM.value, "true").observe(ttfb_s)

                if encoded:
                    if cfg.encoding == "base64":
                        await _send_ws_json(
                            websocket,
                            send_lock,
                            {
                                "type": "audio.delta",
                                "audio": base64.b64encode(encoded).decode("ascii"),
                            },
                        )
                    else:
                        await _send_ws_bytes(websocket, send_lock, encoded)

            if encoder is not None and not cancel_event.is_set():
                tail = await asyncio.to_thread(encoder.finalize)
                if tail:
                    if cfg.encoding == "base64":
                        await _send_ws_json(
                            websocket,
                            send_lock,
                            {
                                "type": "audio.delta",
                                "audio": base64.b64encode(tail).decode("ascii"),
                            },
                        )
                    else:
                        await _send_ws_bytes(websocket, send_lock, tail)

            if not cancel_event.is_set():
                elapsed_done = time.perf_counter() - started
                audio_dur_done = total_samples / float(sample_rate)
                rtf = (elapsed_done / audio_dur_done) if audio_dur_done > 0 else 0.0
                await _send_ws_json(
                    websocket,
                    send_lock,
                    {
                        "type": "session.done",
                        "session_id": session_id,
                        "metrics": {
                            "ttfb_ms": round((ttfb_s or elapsed_done) * 1000.0, 2),
                            "audio_duration_s": round(audio_dur_done, 3),
                            "elapsed_s": round(elapsed_done, 3),
                            "rtf": round(rtf, 3),
                        },
                    },
                )

        consumer_task = asyncio.create_task(_consume_audio())
        consumer_task_holder.append(consumer_task)
        reader_task = asyncio.create_task(_read_client_frames())

        try:
            await consumer_task
        except asyncio.CancelledError:
            status_label = "499"
        except WebSocketDisconnect:
            cancel_event.set()
            status_label = "499"
        except Exception as exc:
            status_code, detail, err_type = classify_worker_error(exc)
            status_label = str(status_code)
            logger.error("websocket_bistream_failed", session_id=session_id, error=str(exc))
            await _send_ws_error(websocket, send_lock, detail, err_type=err_type)
        finally:
            cancel_event.set()
            _drain_and_put_none(text_queue)
            reader_task.cancel()
            consumer_task.cancel()
            await asyncio.gather(reader_task, consumer_task, return_exceptions=True)
            if encoder is not None:
                encoder.close()
            ACTIVE_STREAMS.dec()
            elapsed = time.perf_counter() - started
            audio_dur = total_samples / float(sample_rate)
            REQUESTS_TOTAL.labels(
                "/v1/audio/speech/stream",
                SynthesisMode.BISTREAM.value,
                cfg.response_format.value,
                status_label,
            ).inc()
            REQUEST_DURATION_SECONDS.labels(
                "/v1/audio/speech/stream", SynthesisMode.BISTREAM.value, "true"
            ).observe(elapsed)
            if audio_dur > 0:
                AUDIO_DURATION_SECONDS.labels(SynthesisMode.BISTREAM.value).observe(audio_dur)
                RTF_HISTOGRAM.labels(SynthesisMode.BISTREAM.value).observe(elapsed / audio_dur)

    return router
