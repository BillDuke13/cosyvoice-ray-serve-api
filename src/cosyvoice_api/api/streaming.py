"""Shared bounded upload reader and streaming/buffered HTTP audio response builders."""

from __future__ import annotations

import asyncio
import base64
import time
from collections.abc import AsyncIterator

import numpy as np
import orjson
import structlog
from fastapi import HTTPException, UploadFile, status
from fastapi.responses import Response, StreamingResponse

from cosyvoice_api.audio.decoder import AudioProcessingError, sha256_bytes
from cosyvoice_api.audio.encoder import StreamingAudioEncoder, encode_audio_buffered
from cosyvoice_api.audio.formats import AudioFormat, StreamFormat
from cosyvoice_api.config import Settings
from cosyvoice_api.engine.protocol import ReferenceAudioPayload, SynthesisRequest
from cosyvoice_api.observability import (
    ACTIVE_STREAMS,
    AUDIO_DURATION_SECONDS,
    REQUEST_DURATION_SECONDS,
    REQUESTS_TOTAL,
    RTF_HISTOGRAM,
    TTFB_SECONDS,
)
from cosyvoice_api.serve.client import WorkerClient

logger = structlog.get_logger(__name__)

UPLOAD_CHUNK_BYTES = 64 * 1024


async def read_upload_bounded(upload: UploadFile, *, max_bytes: int, field_name: str) -> bytes:
    """Read an UploadFile into memory while enforcing a hard ``max_bytes`` ceiling."""
    buf = bytearray()
    while True:
        chunk = await upload.read(UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Uploaded '{field_name}' exceeds maximum size of {max_bytes} bytes.",
            )
    if not buf:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded '{field_name}' file is empty.",
        )
    return bytes(buf)


def make_inline_reference(
    raw_bytes: bytes, *, prompt_text: str | None = None
) -> ReferenceAudioPayload:
    return ReferenceAudioPayload(
        raw_bytes=raw_bytes,
        content_sha256=sha256_bytes(raw_bytes),
        voice_id=None,
        prompt_text=prompt_text,
    )


def _format_sse_event(event: str, payload: dict[str, object]) -> bytes:
    data = orjson.dumps(payload).decode("utf-8")
    return f"event: {event}\ndata: {data}\n\n".encode()


async def build_synthesis_http_response(
    *,
    worker: WorkerClient,
    settings: Settings,
    request: SynthesisRequest,
    audio_format: AudioFormat,
    endpoint_label: str,
    stream_format: StreamFormat = StreamFormat.AUDIO,
) -> Response:
    """Execute a synthesis request and return a buffered, chunked audio, or OpenAI SSE response."""
    started = time.perf_counter()

    if not request.stream:
        chunks: list[np.ndarray] = []
        sample_rate = settings.audio.sample_rate
        try:
            async for chunk in worker.synthesize_stream(request):
                sample_rate = chunk.sample_rate
                chunks.append(chunk.samples)
        except AudioProcessingError as exc:
            REQUESTS_TOTAL.labels(
                endpoint_label, request.mode.value, audio_format.value, "400"
            ).inc()
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except ValueError as exc:
            REQUESTS_TOTAL.labels(
                endpoint_label, request.mode.value, audio_format.value, "400"
            ).inc()
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except RuntimeError as exc:
            status_code = 503 if "not loaded" in str(exc).lower() else 500
            REQUESTS_TOTAL.labels(
                endpoint_label, request.mode.value, audio_format.value, str(status_code)
            ).inc()
            raise HTTPException(status_code=status_code, detail=str(exc)) from None

        if not chunks:
            REQUESTS_TOTAL.labels(
                endpoint_label, request.mode.value, audio_format.value, "500"
            ).inc()
            raise HTTPException(status_code=500, detail="Synthesis produced no audio output.")

        combined = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
        encoded = await asyncio.to_thread(
            encode_audio_buffered,
            combined,
            audio_format,
            sample_rate=sample_rate,
            mp3_bitrate=settings.audio.mp3_bitrate,
            opus_bitrate=settings.audio.opus_bitrate,
            aac_bitrate=settings.audio.aac_bitrate,
        )

        elapsed = time.perf_counter() - started
        audio_dur = combined.size / float(sample_rate)
        REQUESTS_TOTAL.labels(endpoint_label, request.mode.value, audio_format.value, "200").inc()
        REQUEST_DURATION_SECONDS.labels(endpoint_label, request.mode.value, "false").observe(
            elapsed
        )
        TTFB_SECONDS.labels(request.mode.value, "false").observe(elapsed)
        AUDIO_DURATION_SECONDS.labels(request.mode.value).observe(audio_dur)
        if audio_dur > 0:
            RTF_HISTOGRAM.labels(request.mode.value).observe(elapsed / audio_dur)

        return Response(
            content=encoded,
            media_type=audio_format.media_type,
            headers={
                "X-Audio-Sample-Rate": str(sample_rate),
                "X-Audio-Format": audio_format.value,
                "X-Audio-Duration-Seconds": f"{audio_dur:.3f}",
            },
        )

    # Streaming mode: continuous PyAV StreamingAudioEncoder (zero inter-chunk glitches)
    async def _stream_bytes() -> AsyncIterator[bytes]:
        ACTIVE_STREAMS.inc()
        encoder: StreamingAudioEncoder | None = None
        total_samples = 0
        sample_rate = settings.audio.sample_rate
        first_chunk_logged = False
        status_label = "200"

        try:
            async for chunk in worker.synthesize_stream(request):
                sample_rate = chunk.sample_rate
                if encoder is None:
                    encoder = StreamingAudioEncoder(
                        audio_format,
                        sample_rate=sample_rate,
                        streaming=True,
                        mp3_bitrate=settings.audio.mp3_bitrate,
                        opus_bitrate=settings.audio.opus_bitrate,
                        aac_bitrate=settings.audio.aac_bitrate,
                    )

                encoded_part = await asyncio.to_thread(encoder.encode_chunk, chunk.samples)
                total_samples += int(chunk.samples.size)

                if not first_chunk_logged:
                    first_chunk_logged = True
                    TTFB_SECONDS.labels(request.mode.value, "true").observe(
                        time.perf_counter() - started
                    )

                if encoded_part:
                    if stream_format == StreamFormat.SSE:
                        yield _format_sse_event(
                            "speech.audio.delta",
                            {
                                "type": "speech.audio.delta",
                                "audio": base64.b64encode(encoded_part).decode("ascii"),
                            },
                        )
                    else:
                        yield encoded_part

            if encoder is not None:
                tail = await asyncio.to_thread(encoder.finalize)
                if tail:
                    if stream_format == StreamFormat.SSE:
                        yield _format_sse_event(
                            "speech.audio.delta",
                            {
                                "type": "speech.audio.delta",
                                "audio": base64.b64encode(tail).decode("ascii"),
                            },
                        )
                    else:
                        yield tail

            if stream_format == StreamFormat.SSE:
                elapsed_done = time.perf_counter() - started
                audio_dur_done = total_samples / float(sample_rate)
                yield _format_sse_event(
                    "speech.audio.done",
                    {
                        "type": "speech.audio.done",
                        "usage": {
                            "audio_duration_seconds": round(audio_dur_done, 3),
                            "elapsed_seconds": round(elapsed_done, 3),
                        },
                    },
                )
        except Exception as exc:
            status_label = "500"
            logger.error("streaming_synthesis_failed", endpoint=endpoint_label, error=str(exc))
            raise
        finally:
            ACTIVE_STREAMS.dec()
            elapsed = time.perf_counter() - started
            audio_dur = total_samples / float(sample_rate)
            REQUESTS_TOTAL.labels(
                endpoint_label, request.mode.value, audio_format.value, status_label
            ).inc()
            REQUEST_DURATION_SECONDS.labels(endpoint_label, request.mode.value, "true").observe(
                elapsed
            )
            if audio_dur > 0:
                AUDIO_DURATION_SECONDS.labels(request.mode.value).observe(audio_dur)
                RTF_HISTOGRAM.labels(request.mode.value).observe(elapsed / audio_dur)

    media_type = (
        "text/event-stream" if stream_format == StreamFormat.SSE else audio_format.media_type
    )
    return StreamingResponse(
        _stream_bytes(),
        media_type=media_type,
        headers={
            "Cache-Control": "no-cache",
            "X-Audio-Sample-Rate": str(settings.audio.sample_rate),
            "X-Audio-Format": audio_format.value,
        },
    )
