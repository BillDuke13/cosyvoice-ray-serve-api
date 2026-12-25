"""Shared fixtures and synthetic audio helpers for CosyVoice 3.0 API tests."""

from __future__ import annotations

import math
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from cosyvoice_api.audio.encoder import build_wav_header, float32_to_pcm16_bytes
from cosyvoice_api.config import (
    AudioSettings,
    IngressSettings,
    ModelSettings,
    Settings,
    WorkerSettings,
)
from cosyvoice_api.engine.protocol import AudioChunk, EngineInfo, SynthesisRequest


def make_sine_wave(
    *,
    duration_s: float = 0.5,
    sample_rate: int = 24000,
    freq_hz: float = 440.0,
    amplitude: float = 0.5,
) -> np.ndarray:
    num_samples = max(int(duration_s * sample_rate), 1)
    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)
    return (amplitude * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)


def make_wav_bytes(
    *,
    duration_s: float = 0.5,
    sample_rate: int = 16000,
    freq_hz: float = 440.0,
) -> bytes:
    samples = make_sine_wave(duration_s=duration_s, sample_rate=sample_rate, freq_hz=freq_hz)
    pcm = float32_to_pcm16_bytes(samples)
    return build_wav_header(sample_rate=sample_rate, data_size=len(pcm)) + pcm


class FakeEngine:
    """Deterministic in-memory TTSEngine fake for fast API and Ray Serve tests."""

    def __init__(
        self,
        *,
        loaded: bool = True,
        device: str = "cpu",
        model_variant: str = "rl",
        precision: str = "float32",
        fail_mid_stream: bool = False,
    ) -> None:
        self._loaded = loaded
        self._device = device
        self._model_variant = model_variant
        self._precision = precision
        self.fail_mid_stream = fail_mid_stream
        self.requests: list[SynthesisRequest] = []
        self.bistream_texts: list[list[str]] = []
        self.evicted_voices: list[str] = []
        self.closed = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> str:
        return self._device

    @property
    def sample_rate(self) -> int:
        return 24000

    def load(self) -> None:
        self._loaded = True

    def close(self) -> None:
        self.closed = True
        self._loaded = False

    def resize_speaker_cache(self, maxsize: int) -> None:
        self._cache_maxsize = maxsize

    def evict_voice_cache(self, voice_id: str) -> int:
        self.evicted_voices.append(voice_id)
        return 1

    def info(self) -> EngineInfo:
        return EngineInfo(
            engine_name="cosyvoice3-fake",
            model_family="cosyvoice3",
            model_id="FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
            model_variant=self._model_variant,
            model_dir="/tmp/fake_model",
            device=self._device,
            precision=self._precision,
            sample_rate=24000,
            loaded=self._loaded,
            speaker_cache_entries=1,
            speaker_cache_maxsize=getattr(self, "_cache_maxsize", 64),
            speaker_cache_hits=3,
            speaker_cache_misses=1,
        )

    def stream_synthesize(
        self,
        request: SynthesisRequest,
        *,
        stop_event: threading.Event | None = None,
    ) -> Iterator[AudioChunk]:
        if not self._loaded:
            raise RuntimeError("CosyVoice 3.0 model is not loaded.")
        self.requests.append(request)

        chunk1 = make_sine_wave(duration_s=0.1, sample_rate=24000, freq_hz=440.0)
        chunk2 = make_sine_wave(duration_s=0.1, sample_rate=24000, freq_hz=660.0)
        if not request.stream:
            combined = np.concatenate([chunk1, chunk2], axis=0)
            yield AudioChunk(samples=combined, sample_rate=24000, chunk_index=0, is_final=True)
            return

        yield AudioChunk(samples=chunk1, sample_rate=24000, chunk_index=0)
        if self.fail_mid_stream:
            raise RuntimeError("synthetic mid-stream failure")
        if stop_event is not None and stop_event.is_set():
            return
        yield AudioChunk(samples=chunk2, sample_rate=24000, chunk_index=1, is_final=True)

    def stream_bistream(
        self,
        request: SynthesisRequest,
        text_chunks: Iterator[str],
        *,
        stop_event: threading.Event | None = None,
    ) -> Iterator[AudioChunk]:
        if not self._loaded:
            raise RuntimeError("CosyVoice 3.0 model is not loaded.")
        self.requests.append(request)
        collected: list[str] = []
        for idx, delta in enumerate(text_chunks):
            if stop_event is not None and stop_event.is_set():
                break
            collected.append(delta)
            yield AudioChunk(
                samples=make_sine_wave(
                    duration_s=0.08, sample_rate=24000, freq_hz=440.0 + idx * 80
                ),
                sample_rate=24000,
                chunk_index=idx,
            )
        self.bistream_texts.append(collected)


def make_test_settings(
    tmp_path: Path,
    *,
    api_keys: str = "",
    cors_allow_origins: str = "*",
    max_ref_bytes: int = 25 * 1024 * 1024,
    worker_min_replicas: int = 1,
    llm_variant: Any = "rl",
) -> Settings:
    settings = Settings(
        root_dir=tmp_path,
        cors_allow_origins=cors_allow_origins,
        api_keys=api_keys,
        model=ModelSettings(llm_variant=llm_variant),
        audio=AudioSettings(max_reference_audio_bytes=max_ref_bytes),
        ingress=IngressSettings(),
        worker=WorkerSettings(min_replicas=worker_min_replicas, num_gpus=0.0),
    )
    settings.ensure_runtime_dirs()
    settings.builtin_voices_dir.mkdir(parents=True, exist_ok=True)
    (settings.builtin_voices_dir / "qwen.wav").write_bytes(make_wav_bytes(duration_s=0.5))
    return settings
