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

from cosyvoice_api.api.auth import verify_websocket_auth
from cosyvoice_api.api.prompts import format_bistream_prompt
from cosyvoice_api.api.schemas import WebSocketStartConfig
from cosyvoice_api.api.streaming import make_inline_reference
from cosyvoice_api.audio.decoder import AudioProcessingError, decode_base64_audio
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


async def _send_ws_error(
    websocket: WebSocket, message: str, err_type: str = "invalid_request_error"
) -> None:
    with contextlib.suppress(Exception):
        await websocket.send_json(
            {"type": "error", "error": {"message": message, "type": err_type}}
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
        if not verify_websocket_auth(websocket, settings.api_keys_set):
            await websocket.close(code=4401, reason="Unauthorized")
            return

        await websocket.accept()
        session_id = uuid.uuid4().hex
        started = time.perf_counter()

        try:
            init_raw = await websocket.receive_json()
        except WebSocketDisconnect:
            return
        except Exception:
            await _send_ws_error(websocket, "Expected JSON 'session.start' frame.")
            await websocket.close(code=1003)
            return

        try:
            cfg = WebSocketStartConfig.model_validate(init_raw)
        except ValidationError as exc:
            await _send_ws_error(websocket, f"Invalid session.start payload: {exc.errors()}")
            await websocket.close(code=1003)
            return

        ref_text = cfg.ref_text.strip() if cfg.ref_text else None
        if cfg.ref_audio is not None:
            try:
                raw_audio = decode_base64_audio(
                    cfg.ref_audio,
                    max_bytes=settings.audio.max_reference_audio_bytes,
                )
            except AudioProcessingError as exc:
                await _send_ws_error(websocket, str(exc))
                await websocket.close(code=1003)
                return
            reference = make_inline_reference(raw_audio, prompt_text=ref_text)
        else:
            try:
                record, reference = voice_store.resolve_reference(cfg.voice)
            except (InvalidVoiceIdError, VoiceNotFoundError) as exc:
                await _send_ws_error(websocket, str(exc))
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

        await websocket.send_json(
            {
                "type": "session.started",
                "session_id": session_id,
                "sample_rate": settings.audio.sample_rate,
                "response_format": cfg.response_format.value,
                "encoding": cfg.encoding,
            }
        )

        text_queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=64)
        cancel_event = asyncio.Event()

        async def _text_iter() -> AsyncIterator[str]:
            while True:
                item = await text_queue.get()
                if item is None:
                    break
                yield item

        async def _read_client_frames() -> None:
            try:
                while not cancel_event.is_set():
                    frame: dict[str, Any] = await websocket.receive_json()
                    msg_type = frame.get("type")
                    if msg_type == "text.delta":
                        delta = frame.get("text", "")
                        if isinstance(delta, str) and delta:
                            await text_queue.put(delta)
                    elif msg_type == "text.done":
                        break
                    elif msg_type == "session.cancel":
                        cancel_event.set()
                        break
                    else:
                        await _send_ws_error(websocket, f"Unknown frame type: {msg_type!r}")
            except WebSocketDisconnect:
                cancel_event.set()
            except Exception as exc:
                cancel_event.set()
                await _send_ws_error(websocket, f"Invalid client frame: {exc}")
            finally:
                await text_queue.put(None)

        ACTIVE_STREAMS.inc()
        reader_task = asyncio.create_task(_read_client_frames())
        encoder: StreamingAudioEncoder | None = None
        total_samples = 0
        sample_rate = settings.audio.sample_rate
        ttfb_s: float | None = None
        status_label = "200"

        try:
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
                        await websocket.send_json(
                            {
                                "type": "audio.delta",
                                "audio": base64.b64encode(encoded).decode("ascii"),
                            }
                        )
                    else:
                        await websocket.send_bytes(encoded)

            if encoder is not None and not cancel_event.is_set():
                tail = await asyncio.to_thread(encoder.finalize)
                if tail:
                    if cfg.encoding == "base64":
                        await websocket.send_json(
                            {
                                "type": "audio.delta",
                                "audio": base64.b64encode(tail).decode("ascii"),
                            }
                        )
                    else:
                        await websocket.send_bytes(tail)

            if not cancel_event.is_set():
                elapsed = time.perf_counter() - started
                audio_dur = total_samples / float(sample_rate)
                rtf = (elapsed / audio_dur) if audio_dur > 0 else 0.0
                await websocket.send_json(
                    {
                        "type": "session.done",
                        "session_id": session_id,
                        "metrics": {
                            "ttfb_ms": round((ttfb_s or elapsed) * 1000.0, 2),
                            "audio_duration_s": round(audio_dur, 3),
                            "elapsed_s": round(elapsed, 3),
                            "rtf": round(rtf, 3),
                        },
                    }
                )
        except WebSocketDisconnect:
            cancel_event.set()
        except Exception as exc:
            status_label = "500"
            logger.error("websocket_bistream_failed", session_id=session_id, error=str(exc))
            await _send_ws_error(websocket, str(exc), err_type="server_error")
        finally:
            cancel_event.set()
            reader_task.cancel()
            await asyncio.gather(reader_task, return_exceptions=True)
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
