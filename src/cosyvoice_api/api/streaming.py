"""Shared bounded upload reader and streaming/buffered HTTP audio response builders."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import time
from collections.abc import AsyncIterator

import numpy as np
import orjson
import structlog
from fastapi import HTTPException, UploadFile, status
from fastapi.responses import Response, StreamingResponse

from cosyvoice_api.audio.decoder import (
    AudioPayloadTooLargeError,
    AudioProcessingError,
    sha256_bytes,
)
from cosyvoice_api.audio.encoder import StreamingAudioEncoder, encode_audio_buffered
from cosyvoice_api.audio.formats import AudioFormat, StreamFormat
from cosyvoice_api.config import Settings
from cosyvoice_api.engine.protocol import AudioChunk, ReferenceAudioPayload, SynthesisRequest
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


def output_sample_rate_for_format(fmt: AudioFormat, source_sample_rate: int) -> int:
    """Return the actual encoded sample rate (Opus resamples to 48000 Hz)."""
    return 48000 if fmt == AudioFormat.OPUS else source_sample_rate


def classify_worker_error(exc: BaseException) -> tuple[int, str, str]:
    """Map worker / Ray Serve exceptions to ``(http_status, sanitized_message, err_type)``.

    Never exposes raw Ray actor tracebacks, internal IPs, or host filesystem paths to clients.
    """
    cause = getattr(exc, "cause", None)
    root: BaseException = cause if isinstance(cause, BaseException) else exc

    if isinstance(root, AudioPayloadTooLargeError):
        return 413, str(root), "payload_too_large"
    if isinstance(root, (AudioProcessingError, ValueError)):
        return 400, str(root), "invalid_request_error"

    cls_names = {c.__name__ for c in type(exc).__mro__} | {c.__name__ for c in type(root).__mro__}
    if cls_names & {
        "BackPressureError",
        "DeploymentUnavailableError",
        "ReplicaUnavailableError",
        "RayServeException",
    }:
        return 503, "TTS service is temporarily overloaded or unavailable.", "service_unavailable"

    if isinstance(root, RuntimeError) and "not loaded" in str(root).lower():
        return 503, "TTS model is not loaded.", "service_unavailable"

    return 500, "Internal synthesis error.", "server_error"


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
    effective_stream = request.stream or stream_format == StreamFormat.SSE

    if not effective_stream:
        chunks: list[np.ndarray] = []
        sample_rate = settings.audio.sample_rate
        try:
            async for chunk in worker.synthesize_stream(request):
                sample_rate = chunk.sample_rate
                chunks.append(chunk.samples)
        except Exception as exc:
            status_code, detail, _ = classify_worker_error(exc)
            REQUESTS_TOTAL.labels(
                endpoint_label, request.mode.value, audio_format.value, str(status_code)
            ).inc()
            if status_code >= 500:
                logger.error(
                    "buffered_synthesis_failed",
                    endpoint=endpoint_label,
                    status_code=status_code,
                    error=str(exc),
                )
            raise HTTPException(status_code=status_code, detail=detail) from None

        if not chunks:
            REQUESTS_TOTAL.labels(
                endpoint_label, request.mode.value, audio_format.value, "500"
            ).inc()
            raise HTTPException(status_code=500, detail="Synthesis produced no audio output.")

        combined = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
        try:
            encoded = await asyncio.to_thread(
                encode_audio_buffered,
                combined,
                audio_format,
                sample_rate=sample_rate,
                mp3_bitrate=settings.audio.mp3_bitrate,
                opus_bitrate=settings.audio.opus_bitrate,
                aac_bitrate=settings.audio.aac_bitrate,
            )
        except AudioProcessingError as exc:
            REQUESTS_TOTAL.labels(
                endpoint_label, request.mode.value, audio_format.value, "500"
            ).inc()
            logger.error("buffered_audio_encode_failed", endpoint=endpoint_label, error=str(exc))
            raise HTTPException(status_code=500, detail="Audio encoding failed.") from None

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

        out_sr = output_sample_rate_for_format(audio_format, sample_rate)
        return Response(
            content=encoded,
            media_type=audio_format.media_type,
            headers={
                "X-Audio-Sample-Rate": str(out_sr),
                "X-Audio-Format": audio_format.value,
                "X-Audio-Duration-Seconds": f"{audio_dur:.3f}",
            },
        )

    # Streaming mode: prime the first chunk before committing HTTP 200 headers so validation,
    # backpressure, and worker-unavailable errors return clean JSON 4xx/503 responses.
    stream_req = (
        request
        if request.stream
        else SynthesisRequest(
            mode=request.mode,
            text=request.text,
            reference=request.reference,
            prompt_text=request.prompt_text,
            instruction=request.instruction,
            source_audio_bytes=request.source_audio_bytes,
            speed=request.speed,
            stream=True,
            seed=request.seed,
            request_id=request.request_id,
        )
    )
    chunk_iter = worker.synthesize_stream(stream_req).__aiter__()
    first_chunk: AudioChunk | None = None
    try:
        first_chunk = await chunk_iter.__anext__()
    except StopAsyncIteration:
        REQUESTS_TOTAL.labels(endpoint_label, request.mode.value, audio_format.value, "500").inc()
        raise HTTPException(status_code=500, detail="Synthesis produced no audio output.") from None
    except Exception as exc:
        with contextlib.suppress(Exception):
            aclose = getattr(chunk_iter, "aclose", None)
            if callable(aclose):
                await aclose()
        status_code, detail, _ = classify_worker_error(exc)
        REQUESTS_TOTAL.labels(
            endpoint_label, request.mode.value, audio_format.value, str(status_code)
        ).inc()
        if status_code >= 500:
            logger.error(
                "streaming_preflight_failed",
                endpoint=endpoint_label,
                status_code=status_code,
                error=str(exc),
            )
        raise HTTPException(status_code=status_code, detail=detail) from None

    initial_sr = first_chunk.sample_rate
    header_sr = output_sample_rate_for_format(audio_format, initial_sr)

    async def _stream_bytes() -> AsyncIterator[bytes]:
        ACTIVE_STREAMS.inc()
        encoder: StreamingAudioEncoder | None = None
        total_samples = 0
        sample_rate = initial_sr
        first_chunk_logged = False
        status_label = "200"

        async def _iter_all() -> AsyncIterator[AudioChunk]:
            assert first_chunk is not None
            yield first_chunk
            async for next_chunk in chunk_iter:
                yield next_chunk

        try:
            encoder = StreamingAudioEncoder(
                audio_format,
                sample_rate=initial_sr,
                streaming=True,
                mp3_bitrate=settings.audio.mp3_bitrate,
                opus_bitrate=settings.audio.opus_bitrate,
                aac_bitrate=settings.audio.aac_bitrate,
            )
            async for chunk in _iter_all():
                sample_rate = chunk.sample_rate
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
        except asyncio.CancelledError:
            status_label = "499"
            raise
        except Exception as exc:
            status_code, detail, err_type = classify_worker_error(exc)
            status_label = str(status_code)
            logger.error("streaming_synthesis_failed", endpoint=endpoint_label, error=str(exc))
            if stream_format == StreamFormat.SSE:
                yield _format_sse_event(
                    "error",
                    {"type": "error", "error": {"message": detail, "type": err_type}},
                )
                return
            raise
        finally:
            try:
                if encoder is not None:
                    encoder.close()
                with contextlib.suppress(Exception):
                    aclose = getattr(chunk_iter, "aclose", None)
                    if callable(aclose):
                        await aclose()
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
            "X-Audio-Sample-Rate": str(header_sr),
            "X-Audio-Format": audio_format.value,
        },
    )
