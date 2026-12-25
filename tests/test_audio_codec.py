"""Tests for in-memory PyAV + soxr audio decoding and continuous 6-format streaming encoding."""

from __future__ import annotations

import base64
import struct

import numpy as np
import pytest

from cosyvoice_api.audio.decoder import (
    AudioPayloadTooLargeError,
    AudioProcessingError,
    decode_audio_bytes,
    decode_base64_audio,
)
from cosyvoice_api.audio.encoder import (
    StreamingAudioEncoder,
    build_wav_header,
    encode_audio_buffered,
    normalize_audio_array,
)
from cosyvoice_api.audio.formats import AudioFormat
from tests.conftest import make_sine_wave, make_wav_bytes


@pytest.mark.parametrize(
    "fmt",
    [
        AudioFormat.PCM,
        AudioFormat.WAV,
        AudioFormat.MP3,
        AudioFormat.OPUS,
        AudioFormat.FLAC,
        AudioFormat.AAC,
    ],
)
def test_buffered_and_streaming_encode_all_six_formats(fmt: AudioFormat) -> None:
    samples = make_sine_wave(duration_s=0.6, sample_rate=24000, freq_hz=440.0)

    # 1. Buffered encoding
    buffered = encode_audio_buffered(samples, fmt, sample_rate=24000)
    assert len(buffered) > 64

    # 2. Continuous multi-chunk streaming encoding (3 chunks of 200ms)
    with StreamingAudioEncoder(fmt, sample_rate=24000, streaming=True) as enc:
        expected_sr = 48000 if fmt == AudioFormat.OPUS else 24000
        assert enc.output_sample_rate == expected_sr
        streamed_parts: list[bytes] = []
        step = len(samples) // 3
        incremental_non_empty = 0
        for idx in range(3):
            part = enc.encode_chunk(samples[idx * step : (idx + 1) * step])
            if part:
                streamed_parts.append(part)
                incremental_non_empty += 1
        # Real-time streaming (including Opus via Ogg page_duration) must emit before finalize()
        assert incremental_non_empty >= 2
        tail = enc.finalize()
        if tail:
            streamed_parts.append(tail)
    streamed = b"".join(streamed_parts)
    assert len(streamed) > 64

    if fmt == AudioFormat.PCM:
        assert len(buffered) == len(samples) * 2
        assert len(streamed) == (step * 3) * 2
    else:
        # Every container format (WAV/MP3/OPUS/FLAC/AAC) must decode cleanly back via PyAV
        (decoded_buf,) = decode_audio_bytes(buffered, target_sample_rates=(24000,))
        (decoded_stream,) = decode_audio_bytes(streamed, target_sample_rates=(24000,))
        assert decoded_buf.size > 4000
        assert decoded_stream.size > 4000
        assert float(np.max(np.abs(decoded_buf))) > 0.05


def test_decode_audio_bytes_resamples_caps_duration_and_rejects_bad_inputs() -> None:
    wav_48k = make_wav_bytes(duration_s=2.0, sample_rate=48000, freq_hz=300.0)
    wav_16k, wav_24k = decode_audio_bytes(
        wav_48k, max_duration_s=1.0, target_sample_rates=(16000, 24000)
    )
    assert wav_16k.shape == (16000,)
    assert wav_24k.shape == (24000,)
    assert np.isfinite(wav_16k).all()
    assert np.isfinite(wav_24k).all()

    with pytest.raises(AudioProcessingError):
        decode_audio_bytes(b"")

    with pytest.raises(AudioProcessingError):
        decode_audio_bytes(b"not-valid-audio-data-at-all")

    # Reject clips shorter than 0.1s (which would crash Flow/Whisper/Kaldi feature extraction)
    tiny_wav = make_wav_bytes(duration_s=0.015, sample_rate=16000)
    with pytest.raises(AudioProcessingError, match="too short"):
        decode_audio_bytes(tiny_wav)

    # Reject forged extreme sample-rate headers (RAM amplification defense)
    pcm = struct.pack("<10h", *([0] * 10))
    forged_low_sr = build_wav_header(sample_rate=100, data_size=len(pcm)) + pcm
    with pytest.raises(AudioProcessingError, match="sample rate"):
        decode_audio_bytes(forged_low_sr)


def test_decode_base64_audio_and_non_boosting_peak_limiter() -> None:
    wav = make_wav_bytes(duration_s=0.2)
    b64 = base64.b64encode(wav).decode("ascii")

    assert decode_base64_audio(b64, max_bytes=len(wav) + 10) == wav
    assert decode_base64_audio(f"data:audio/wav;base64,{b64}", max_bytes=len(wav) + 10) == wav

    with pytest.raises(AudioPayloadTooLargeError, match="exceeds maximum"):
        decode_base64_audio(b64, max_bytes=16)

    with pytest.raises(AudioProcessingError):
        decode_base64_audio("!!!not-base64!!!", max_bytes=1024)

    # Quiet pauses must NOT be amplified (prevents +46 dB noise bursts / chunk clicks)
    quiet = np.array([0.005, -0.002, 0.001], dtype=np.float32)
    assert np.allclose(normalize_audio_array(quiet), quiet)

    # Over-unity peaks are safely attenuated into [-1, 1]
    hot = np.array([2.0, -1.0, 0.5], dtype=np.float32)
    limited = normalize_audio_array(hot)
    assert pytest.approx(float(np.max(np.abs(limited))), abs=1e-5) == 1.0

    silence = np.zeros(10, dtype=np.float32)
    assert np.allclose(normalize_audio_array(silence), silence)


def test_streaming_audio_encoder_concurrent_encode_and_close_thread_safe() -> None:
    import threading

    chunk = make_sine_wave(duration_s=0.1, sample_rate=24000, freq_hz=440.0)
    unexpected: list[BaseException] = []

    for _ in range(10):
        enc = StreamingAudioEncoder(AudioFormat.MP3, sample_rate=24000, streaming=True)
        barrier = threading.Barrier(2)

        def _encode_loop(
            encoder: StreamingAudioEncoder = enc, bar: threading.Barrier = barrier
        ) -> None:
            bar.wait()
            for _ in range(5):
                try:
                    encoder.encode_chunk(chunk)
                except AudioProcessingError:
                    return
                except BaseException as exc:  # pragma: no cover - regression guard
                    unexpected.append(exc)
                    return

        def _close_now(
            encoder: StreamingAudioEncoder = enc, bar: threading.Barrier = barrier
        ) -> None:
            bar.wait()
            try:
                encoder.close()
            except BaseException as exc:  # pragma: no cover - regression guard
                unexpected.append(exc)

        t1 = threading.Thread(target=_encode_loop)
        t2 = threading.Thread(target=_close_now)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        enc.close()

    assert unexpected == []
