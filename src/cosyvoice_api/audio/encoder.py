"""In-memory continuous streaming and buffered audio encoding via PyAV.

Supports PCM, WAV, MP3 (libmp3lame), Opus (Ogg/libopus), FLAC, and AAC (ADTS)
with zero temp files, zero subprocesses, and gapless continuous codec state.
"""

from __future__ import annotations

import contextlib
import io
import logging
import struct
import threading
from typing import Any

import av
import numpy as np

from cosyvoice_api.audio.decoder import AudioProcessingError
from cosyvoice_api.audio.formats import AudioFormat

logger = logging.getLogger(__name__)


def validate_audio_tensor(audio_tensor: Any) -> bool:
    """Return True if ``audio_tensor`` is a non-empty, finite array/tensor."""
    if hasattr(audio_tensor, "detach"):
        try:
            arr = np.asarray(audio_tensor.detach().cpu().float().numpy())
        except Exception as exc:
            logger.warning("Invalid audio output tensor conversion failed: %s", exc)
            return False
    elif isinstance(audio_tensor, np.ndarray):
        arr = audio_tensor
    else:
        logger.warning("Invalid audio output: unexpected type %s", type(audio_tensor))
        return False

    if arr.size == 0:
        logger.warning("Invalid audio output: empty tensor")
        return False
    if not np.isfinite(arr).all():
        logger.warning("Invalid audio output: contains NaN or Inf")
        return False
    return True


def normalize_audio_array(samples: np.ndarray) -> np.ndarray:
    """Safely limit mono float32 samples into [-1, 1] without amplifying quiet pauses.

    If ``peak > 1.0``, attenuates proportionally so transients do not hard-clip;
    peaks already within ``[-1, 1]`` are preserved verbatim to keep continuous gain across chunks.
    """
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak > 1.0:
        arr = arr / peak
    return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)


def float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    """Convert float32 mono samples in [-1, 1] to little-endian signed 16-bit PCM bytes."""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    int16 = np.rint(clipped * 32767.0).astype("<i2", copy=False)
    return int16.tobytes()


def build_wav_header(
    *,
    sample_rate: int,
    num_channels: int = 1,
    bits_per_sample: int = 16,
    data_size: int | None = None,
) -> bytes:
    """Build a 44-byte RIFF/WAV header (0xFFFFFFFF sizes when ``data_size is None``)."""
    byte_rate = sample_rate * num_channels * (bits_per_sample // 8)
    block_align = num_channels * (bits_per_sample // 8)
    if data_size is None:
        riff_chunk_size = 0xFFFFFFFF
        data_chunk_size = 0xFFFFFFFF
    else:
        riff_chunk_size = 36 + data_size
        data_chunk_size = data_size

    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_chunk_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM format
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_chunk_size,
    )


class _DrainableStreamBuffer(io.RawIOBase):
    """Non-seekable write-only memory sink that exposes incremental encoded bytes for streaming."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def write(self, b: Any) -> int:
        view = memoryview(b)
        self._buf.extend(view)
        return len(view)

    def drain(self) -> bytes:
        if not self._buf:
            return b""
        data = bytes(self._buf)
        self._buf.clear()
        return data


class StreamingAudioEncoder:
    """Thread-safe continuous in-memory encoder supporting all 6 AudioFormat targets."""

    def __init__(
        self,
        fmt: AudioFormat,
        *,
        sample_rate: int = 24000,
        streaming: bool = True,
        mp3_bitrate: int = 192_000,
        opus_bitrate: int = 64_000,
        aac_bitrate: int = 128_000,
    ) -> None:
        self.fmt = fmt
        self.sample_rate = sample_rate
        self.streaming = streaming
        self._lock = threading.Lock()
        self._closed = False
        self._wav_header_emitted = False
        self._buffered_pcm: bytearray = bytearray()

        # PyAV state (used for MP3 / OPUS / FLAC / AAC)
        self._sink: _DrainableStreamBuffer | io.BytesIO | None = None
        self._container: av.container.OutputContainer | None = None
        self._stream: av.audio.stream.AudioStream | None = None
        self._resampler: av.audio.resampler.AudioResampler | None = None
        self._pts: int = 0
        self._target_rate: int = sample_rate

        if fmt in {AudioFormat.MP3, AudioFormat.OPUS, AudioFormat.FLAC, AudioFormat.AAC}:
            self._init_pyav_encoder(
                fmt=fmt,
                sample_rate=sample_rate,
                streaming=streaming,
                mp3_bitrate=mp3_bitrate,
                opus_bitrate=opus_bitrate,
                aac_bitrate=aac_bitrate,
            )

    @property
    def output_sample_rate(self) -> int:
        """Actual encoded output sample rate (48000 Hz for Opus, otherwise source sample_rate)."""
        return self._target_rate

    def __enter__(self) -> StreamingAudioEncoder:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _init_pyav_encoder(
        self,
        *,
        fmt: AudioFormat,
        sample_rate: int,
        streaming: bool,
        mp3_bitrate: int,
        opus_bitrate: int,
        aac_bitrate: int,
    ) -> None:
        container_map: dict[AudioFormat, tuple[str, str, int, int | None]] = {
            AudioFormat.MP3: ("mp3", "libmp3lame", sample_rate, mp3_bitrate),
            AudioFormat.OPUS: ("ogg", "libopus", 48000, opus_bitrate),
            AudioFormat.FLAC: ("flac", "flac", sample_rate, None),
            AudioFormat.AAC: ("adts", "aac", sample_rate, aac_bitrate),
        }
        mux_fmt, codec_name, target_rate, bitrate = container_map[fmt]
        self._target_rate = target_rate

        # Non-seekable sink yields incremental bytes on every chunk; seekable BytesIO allows
        # final container metadata updates (e.g. FLAC MD5/sample count) for buffered responses.
        self._sink = _DrainableStreamBuffer() if streaming else io.BytesIO()
        open_options: dict[str, str] | None = None
        if streaming and fmt == AudioFormat.OPUS:
            # Flush Ogg pages every 40ms instead of FFmpeg's default 1s page buffer.
            open_options = {"page_duration": "40000", "flush_packets": "1"}

        container: av.container.OutputContainer | None = None
        try:
            container = av.open(self._sink, mode="w", format=mux_fmt, options=open_options)
            stream = container.add_stream(codec_name, rate=target_rate, layout="mono")
            if not isinstance(stream, av.audio.stream.AudioStream):
                raise AudioProcessingError(f"Expected AudioStream for codec '{codec_name}'.")
            if bitrate is not None:
                stream.codec_context.bit_rate = bitrate
            sample_fmt = stream.codec_context.format
            if sample_fmt is None:
                raise AudioProcessingError(
                    f"Codec '{codec_name}' did not negotiate a sample format."
                )
            target_sample_fmt = sample_fmt.name
            self._container = container
            self._stream = stream
            self._resampler = av.audio.resampler.AudioResampler(
                format=target_sample_fmt,
                layout="mono",
                rate=target_rate,
            )
        except Exception as exc:
            if container is not None:
                with contextlib.suppress(Exception):
                    container.close()
            raise AudioProcessingError(
                f"Failed to initialize PyAV encoder for format '{fmt.value}': {exc}"
            ) from exc

    def _close_locked(self) -> None:
        self._closed = True
        self._buffered_pcm.clear()
        if self._container is not None:
            container = self._container
            self._container = None
            with contextlib.suppress(Exception):
                container.close()

    def encode_chunk(self, samples: np.ndarray) -> bytes:
        """Encode a mono float32 chunk and return newly available output bytes."""
        with self._lock:
            if self._closed:
                raise AudioProcessingError(
                    "Cannot encode after StreamingAudioEncoder is finalized."
                )
            arr = np.asarray(samples, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.reshape(-1)
            if arr.size == 0:
                return b""

            if self.fmt == AudioFormat.PCM:
                return float32_to_pcm16_bytes(arr)

            if self.fmt == AudioFormat.WAV:
                pcm_bytes = float32_to_pcm16_bytes(arr)
                if self.streaming:
                    prefix = b""
                    if not self._wav_header_emitted:
                        prefix = build_wav_header(sample_rate=self.sample_rate, data_size=None)
                        self._wav_header_emitted = True
                    return prefix + pcm_bytes
                self._buffered_pcm.extend(pcm_bytes)
                return b""

            if self._container is None or self._stream is None or self._resampler is None:
                raise AudioProcessingError("StreamingAudioEncoder container is closed.")

            try:
                frame_in = av.AudioFrame.from_ndarray(
                    np.ascontiguousarray(arr[None, :], dtype=np.float32),
                    format="fltp",
                    layout="mono",
                )
                frame_in.sample_rate = self.sample_rate

                for resampled_frame in self._resampler.resample(frame_in):
                    resampled_frame.pts = self._pts
                    self._pts += resampled_frame.samples
                    for packet in self._stream.encode(resampled_frame):
                        self._container.mux(packet)
            except Exception as exc:
                raise AudioProcessingError(
                    f"PyAV chunk encoding failed for format '{self.fmt.value}': {exc}"
                ) from exc

            if isinstance(self._sink, _DrainableStreamBuffer):
                return self._sink.drain()
            return b""

    def finalize(self) -> bytes:
        """Flush buffered codec frames, close native resources, and return remaining bytes."""
        with self._lock:
            if self._closed:
                return b""
            self._closed = True

            if self.fmt == AudioFormat.PCM:
                return b""

            if self.fmt == AudioFormat.WAV:
                if self.streaming:
                    return b""
                header = build_wav_header(
                    sample_rate=self.sample_rate, data_size=len(self._buffered_pcm)
                )
                data = header + bytes(self._buffered_pcm)
                self._buffered_pcm.clear()
                return data

            if self._container is None or self._stream is None or self._resampler is None:
                return b""

            try:
                for flushed_frame in self._resampler.resample(None):
                    flushed_frame.pts = self._pts
                    self._pts += flushed_frame.samples
                    for packet in self._stream.encode(flushed_frame):
                        self._container.mux(packet)
                for packet in self._stream.encode(None):
                    self._container.mux(packet)
                self._container.close()
                self._container = None
            except Exception as exc:
                self._close_locked()
                raise AudioProcessingError(
                    f"PyAV finalization failed for format '{self.fmt.value}': {exc}"
                ) from exc

            if isinstance(self._sink, _DrainableStreamBuffer):
                return self._sink.drain()
            assert isinstance(self._sink, io.BytesIO)
            return self._sink.getvalue()

    def close(self) -> None:
        """Release underlying native PyAV container resources cleanly (idempotent, thread-safe)."""
        with self._lock:
            self._close_locked()


def encode_audio_buffered(
    samples: np.ndarray,
    fmt: AudioFormat,
    *,
    sample_rate: int = 24000,
    mp3_bitrate: int = 192_000,
    opus_bitrate: int = 64_000,
    aac_bitrate: int = 128_000,
) -> bytes:
    """Convenience helper encoding a complete mono float32 waveform to bytes in memory."""
    with StreamingAudioEncoder(
        fmt,
        sample_rate=sample_rate,
        streaming=False,
        mp3_bitrate=mp3_bitrate,
        opus_bitrate=opus_bitrate,
        aac_bitrate=aac_bitrate,
    ) as encoder:
        head = encoder.encode_chunk(samples)
        tail = encoder.finalize()
        return head + tail
