"""Strongly-typed Pydantic v2 schemas for OpenAI, Native TTS, Voices, Ops, and WebSocket APIs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cosyvoice_api.audio.formats import AudioFormat, StreamFormat
from cosyvoice_api.config import MAX_TTS_SPEED, MIN_TTS_SPEED


class ErrorDetail(BaseModel):
    message: str
    type: str = "invalid_request_error"
    code: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class OpenAISpeechRequest(BaseModel):
    """OpenAI-compatible ``POST /v1/audio/speech`` payload with CosyVoice 3.0 extensions."""

    model_config = ConfigDict(extra="ignore")

    model: str = Field(
        default="cosyvoice3",
        description="Model identifier (e.g. cosyvoice3, cosyvoice3-rl, Fun-CosyVoice3-0.5B-2512).",
    )
    input: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        description="Text to synthesize into speech.",
    )
    voice: str = Field(
        default="qwen",
        description="Built-in or custom registered voice ID.",
    )
    response_format: AudioFormat = Field(
        default=AudioFormat.MP3,
        description="Output audio format: mp3, wav, pcm, opus, flac, or aac.",
    )
    speed: float = Field(
        default=1.0,
        ge=MIN_TTS_SPEED,
        le=MAX_TTS_SPEED,
        description="Speech rate multiplier in [0.5, 2.0].",
    )
    instructions: str | None = Field(
        default=None,
        max_length=1000,
        description="Optional natural-language style, dialect, or emotion instruction.",
    )
    stream: bool = Field(
        default=False,
        description="Stream audio chunks incrementally as they are generated.",
    )
    stream_format: StreamFormat = Field(
        default=StreamFormat.AUDIO,
        description="Streaming transport format when stream=true: raw 'audio' or OpenAI 'sse'.",
    )
    ref_audio: str | None = Field(
        default=None,
        max_length=40_000_000,
        description=(
            "Optional inline base64 or data:audio/...;base64,... reference clip for cloning."
        ),
    )
    ref_text: str | None = Field(
        default=None,
        max_length=2000,
        description=(
            "Optional transcript of inline ref_audio (enables zero-shot mode with ref_audio)."
        ),
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        le=2**31 - 1,
        description="Optional deterministic random seed.",
    )

    @field_validator("input")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("'input' must not be blank.")
        return cleaned


class InstructTTSRequest(BaseModel):
    """Native ``POST /v1/tts/instruct`` request."""

    text: str = Field(..., min_length=1, max_length=10_000)
    instruction: str = Field(..., min_length=1, max_length=1000)
    voice: str = Field(default="qwen")
    response_format: AudioFormat = Field(default=AudioFormat.MP3)
    speed: float = Field(default=1.0, ge=MIN_TTS_SPEED, le=MAX_TTS_SPEED)
    stream: bool = Field(default=False)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)

    @field_validator("text", "instruction")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class ModelObject(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "FunAudioLLM"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelObject]


class VoiceInfo(BaseModel):
    voice_id: str
    source: Literal["builtin", "custom"]
    has_reference_text: bool
    reference_text: str | None = None
    description: str | None = None
    content_sha256: str
    created_at: float


class VoiceListResponse(BaseModel):
    voices: list[VoiceInfo]
    default_voice: str


class VoiceDeleteResponse(BaseModel):
    voice_id: str
    deleted: bool = True
    evicted_cache_entries: int = 0


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    timestamp: str


class ReadyResponse(BaseModel):
    status: Literal["ready", "scaled_to_zero", "unhealthy"]
    worker_ready: bool
    device: str
    model_variant: str
    precision: str
    timestamp: str


class ConfigResponse(BaseModel):
    version: str
    engine_name: str
    model_family: str
    model_id: str
    model_variant: str
    model_source: str
    device: str
    precision: str
    sample_rate: int
    reference_sample_rate: int
    default_voice: str
    available_voices: list[str]
    supported_formats: list[str]
    speaker_cache: dict[str, int]
    topology: dict[str, Any]


class WebSocketStartConfig(BaseModel):
    """Initial client frame for ``WS /v1/audio/speech/stream``."""

    type: Literal["session.start"] = "session.start"
    voice: str = "qwen"
    response_format: AudioFormat = AudioFormat.PCM
    encoding: Literal["binary", "base64"] = "binary"
    speed: float = Field(default=1.0, ge=MIN_TTS_SPEED, le=MAX_TTS_SPEED)
    instructions: str | None = Field(default=None, max_length=1000)
    ref_audio: str | None = Field(default=None, max_length=40_000_000)
    ref_text: str | None = Field(default=None, max_length=2000)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
