"""In-memory audio decoding and resampling via PyAV and soxr (zero temp files or subprocesses)."""

from __future__ import annotations

import base64
import hashlib
import io
import math

import av
import numpy as np
import soxr

MIN_SOURCE_SAMPLE_RATE = 4000
MAX_SOURCE_SAMPLE_RATE = 384000


class AudioProcessingError(RuntimeError):
    """Raised when audio decoding, resampling, or encoding fails."""


class AudioPayloadTooLargeError(AudioProcessingError):
    """Raised when an uploaded or inline base64 audio payload exceeds configured byte limits."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def decode_base64_audio(value: str, *, max_bytes: int) -> bytes:
    """Decode a raw base64 string or ``data:audio/...;base64,...`` URI into bounded bytes."""
    cleaned = value.strip()
    if not cleaned:
        raise AudioProcessingError("Reference audio data is empty.")

    if cleaned.startswith("data:"):
        header, sep, payload = cleaned.partition(",")
        if not sep or ";base64" not in header.lower():
            raise AudioProcessingError(
                "Data URI for reference audio must use base64 encoding (data:audio/...;base64,...)."
            )
        b64_data = payload.strip()
    else:
        b64_data = cleaned

    # Upper-bound check before allocating decoded bytes
    estimated_bytes = (len(b64_data) * 3) // 4
    if estimated_bytes > max_bytes + 4:
        raise AudioPayloadTooLargeError(
            f"Decoded reference audio exceeds maximum allowed size of {max_bytes} bytes."
        )

    try:
        raw = base64.b64decode(b64_data, validate=True)
    except Exception as exc:
        raise AudioProcessingError(f"Invalid base64 reference audio payload: {exc}") from exc

    if not raw:
        raise AudioProcessingError("Decoded reference audio is empty.")
    if len(raw) > max_bytes:
        raise AudioPayloadTooLargeError(
            f"Decoded reference audio ({len(raw)} bytes) exceeds maximum size ({max_bytes} bytes)."
        )
    return raw


def decode_audio_bytes(
    raw_bytes: bytes,
    *,
    max_duration_s: float = 30.0,
    min_duration_s: float = 0.1,
    target_sample_rates: tuple[int, ...] = (16000, 24000),
) -> tuple[np.ndarray, ...]:
    """Decode arbitrary audio container bytes in memory into mono float32 arrays at target rates.

    Enforces ``max_duration_s`` incrementally while decoding, bounds source sample rates against
    forged-header RAM amplification, and rejects clips shorter than ``min_duration_s``.
    """
    if not raw_bytes:
        raise AudioProcessingError("Audio payload is empty.")

    try:
        with av.open(io.BytesIO(raw_bytes), mode="r") as container:
            audio_streams = [
                s for s in container.streams if isinstance(s, av.audio.stream.AudioStream)
            ]
            if not audio_streams:
                raise AudioProcessingError("No audio stream found in uploaded media.")
            stream = audio_streams[0]
            orig_sr = int(stream.codec_context.sample_rate or 0)
            if not (MIN_SOURCE_SAMPLE_RATE <= orig_sr <= MAX_SOURCE_SAMPLE_RATE):
                raise AudioProcessingError(
                    f"Unsupported reference audio sample rate {orig_sr} Hz "
                    f"(expected {MIN_SOURCE_SAMPLE_RATE}-{MAX_SOURCE_SAMPLE_RATE} Hz)."
                )

            resampler = av.audio.resampler.AudioResampler(
                format="fltp", layout="mono", rate=orig_sr
            )
            max_orig_samples = max(math.ceil(max_duration_s * orig_sr), 1)

            chunks: list[np.ndarray] = []
            collected = 0
            for frame in container.decode(stream):
                if not isinstance(frame, av.AudioFrame):
                    continue
                for resampled in resampler.resample(frame):
                    arr = np.asarray(resampled.to_ndarray(), dtype=np.float32)
                    mono = arr.mean(axis=0) if arr.ndim > 1 else arr
                    remaining = max_orig_samples - collected
                    if remaining <= 0:
                        break
                    if mono.size > remaining:
                        mono = mono[:remaining]
                    if mono.size > 0:
                        chunks.append(np.ascontiguousarray(mono, dtype=np.float32))
                        collected += int(mono.size)
                if collected >= max_orig_samples:
                    break

            # Flush resampler tail
            if collected < max_orig_samples:
                for resampled in resampler.resample(None):
                    arr = np.asarray(resampled.to_ndarray(), dtype=np.float32)
                    mono = arr.mean(axis=0) if arr.ndim > 1 else arr
                    remaining = max_orig_samples - collected
                    if remaining <= 0:
                        break
                    if mono.size > remaining:
                        mono = mono[:remaining]
                    if mono.size > 0:
                        chunks.append(np.ascontiguousarray(mono, dtype=np.float32))
                        collected += int(mono.size)
    except AudioProcessingError:
        raise
    except Exception as exc:
        raise AudioProcessingError(f"Failed to decode audio payload: {exc}") from exc

    if not chunks:
        raise AudioProcessingError("Audio payload decoded to zero samples.")

    waveform = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
    if not np.isfinite(waveform).all():
        raise AudioProcessingError("Decoded audio contains NaN or Inf values.")

    duration_s = waveform.size / float(orig_sr)
    if duration_s < min_duration_s:
        raise AudioProcessingError(
            f"Reference audio is too short ({duration_s:.3f}s); minimum is {min_duration_s:.2f}s."
        )

    outputs: list[np.ndarray] = []
    for target_sr in target_sample_rates:
        if target_sr == orig_sr:
            out = waveform.copy()
        else:
            out = np.asarray(
                soxr.resample(waveform, orig_sr, target_sr, quality="HQ"),
                dtype=np.float32,
            )
        max_target = math.ceil(max_duration_s * target_sr)
        if out.size > max_target:
            out = out[:max_target]
        outputs.append(np.ascontiguousarray(out, dtype=np.float32))

    return tuple(outputs)
