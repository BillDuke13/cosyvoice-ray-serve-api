"""Pluggable TTSEngine protocol and synthesis domain types."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

import numpy as np


class SynthesisMode(StrEnum):
    ZERO_SHOT = "zero_shot"
    CROSS_LINGUAL = "cross_lingual"
    INSTRUCT = "instruct"
    VOICE_CONVERSION = "voice_conversion"
    BISTREAM = "bistream"


@dataclass(frozen=True, slots=True)
class ReferenceAudioPayload:
    """In-memory reference audio bytes + stable cache identity."""

    raw_bytes: bytes
    content_sha256: str
    voice_id: str | None = None
    prompt_text: str | None = None


@dataclass(frozen=True, slots=True)
class SynthesisRequest:
    """Backend-agnostic synthesis request sent to a TTSEngine / Ray Serve Worker."""

    mode: SynthesisMode
    text: str = ""
    reference: ReferenceAudioPayload | None = None
    prompt_text: str | None = None
    instruction: str | None = None
    source_audio_bytes: bytes | None = None
    speed: float = 1.0
    stream: bool = False
    seed: int | None = None
    request_id: str = ""


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """Single chunk of normalized mono float32 PCM samples at ``sample_rate``."""

    samples: np.ndarray  # shape (num_samples,), dtype float32, values in [-1, 1]
    sample_rate: int
    chunk_index: int
    is_final: bool = False


@dataclass(frozen=True, slots=True)
class EngineInfo:
    """Runtime metadata describing the active TTS engine and loaded checkpoint."""

    engine_name: str
    model_family: str
    model_id: str
    model_variant: str
    model_dir: str
    device: str
    precision: str
    sample_rate: int
    loaded: bool
    speaker_cache_entries: int = 0
    speaker_cache_maxsize: int = 64
    speaker_cache_hits: int = 0
    speaker_cache_misses: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class TTSEngine(Protocol):
    """Protocol implemented by CosyVoice3Engine and future inference backends (e.g. vLLM-Omni)."""

    @property
    def is_loaded(self) -> bool: ...

    @property
    def device(self) -> str: ...

    @property
    def sample_rate(self) -> int: ...

    def load(self) -> None: ...

    def close(self) -> None: ...

    def info(self) -> EngineInfo: ...

    def resize_speaker_cache(self, maxsize: int) -> None: ...

    def evict_voice_cache(self, voice_id: str) -> int: ...

    def stream_synthesize(
        self,
        request: SynthesisRequest,
        *,
        stop_event: threading.Event | None = None,
    ) -> Iterator[AudioChunk]: ...

    def stream_bistream(
        self,
        request: SynthesisRequest,
        text_chunks: Iterator[str],
        *,
        stop_event: threading.Event | None = None,
    ) -> Iterator[AudioChunk]: ...
