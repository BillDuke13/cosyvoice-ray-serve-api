"""Typed environment-driven configuration via pydantic-settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from cosyvoice_api.models.cosyvoice3.pipeline import CompileMode, LLMVariant, PrecisionMode

ModelSource = Literal["auto", "huggingface", "modelscope"]
LogFormat = Literal["console", "json"]

SAMPLE_RATE = 24000
REFERENCE_AUDIO_SAMPLE_RATE = 16000
MAX_REFERENCE_AUDIO_DURATION_S = 30.0
MIN_TTS_SPEED = 0.5
MAX_TTS_SPEED = 2.0

DEFAULT_MODEL_ID = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
DEFAULT_MODEL_DIR_NAME = "Fun-CosyVoice3-0.5B"
DEFAULT_VOICE = "qwen"


def _resolve_default_root_dir() -> Path:
    repo_candidate = Path(__file__).resolve().parents[2]
    if (repo_candidate / "assets" / "voices").is_dir():
        return repo_candidate
    return Path.cwd()


PACKAGE_ROOT = _resolve_default_root_dir()


def _parse_csv(raw: str | list[str] | tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(raw, str):
        return tuple(part.strip() for part in raw.split(",") if part.strip())
    return tuple(str(part).strip() for part in raw if str(part).strip())


class ModelSettings(BaseSettings):
    """CosyVoice 3.0 checkpoint coordinates, hub source, precision, and caching."""

    model_config = SettingsConfigDict(
        env_prefix="COSYVOICE_",
        extra="ignore",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    model_id: str = DEFAULT_MODEL_ID
    model_dir_name: str = DEFAULT_MODEL_DIR_NAME
    model_source: ModelSource = "auto"
    hf_revision: str = "main"
    modelscope_revision: str = "master"
    llm_variant: LLMVariant = "rl"
    precision: PrecisionMode = "auto"
    compile_mode: CompileMode = "none"
    default_voice: str = DEFAULT_VOICE
    speaker_cache_size: int = Field(default=64, ge=1, le=2048)

    @property
    def checkpoint_filename(self) -> str:
        return "llm.rl.pt" if self.llm_variant == "rl" else "llm.pt"


class AudioSettings(BaseSettings):
    """Audio decoding/encoding limits and defaults."""

    model_config = SettingsConfigDict(
        env_prefix="AUDIO_",
        extra="ignore",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    sample_rate: int = SAMPLE_RATE
    reference_sample_rate: int = REFERENCE_AUDIO_SAMPLE_RATE
    max_reference_audio_bytes: int = Field(default=25 * 1024 * 1024, ge=1024)
    max_reference_duration_s: float = Field(default=MAX_REFERENCE_AUDIO_DURATION_S, gt=0.0, le=30.0)
    mp3_bitrate: int = Field(default=192_000, ge=32_000, le=320_000)
    opus_bitrate: int = Field(default=64_000, ge=16_000, le=256_000)
    aac_bitrate: int = Field(default=128_000, ge=32_000, le=320_000)


class IngressSettings(BaseSettings):
    """Ray Serve CPU HTTP/WebSocket ingress deployment configuration."""

    model_config = SettingsConfigDict(
        env_prefix="INGRESS_",
        extra="ignore",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    min_replicas: int = Field(default=1, ge=1)
    initial_replicas: int = Field(default=1, ge=1)
    max_replicas: int = Field(default=4, ge=1)
    target_ongoing_requests: int = Field(default=32, ge=1)
    max_ongoing_requests: int = Field(default=64, ge=1)
    max_queued_requests: int = Field(default=128, ge=-1)
    num_cpus: float = Field(default=1.0, gt=0.0)
    health_check_period_s: float = Field(default=15.0, gt=0.0)
    health_check_timeout_s: float = Field(default=30.0, gt=0.0)
    graceful_shutdown_timeout_s: float = Field(default=30.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> IngressSettings:
        if self.min_replicas > self.max_replicas:
            raise ValueError(
                f"INGRESS_MIN_REPLICAS ({self.min_replicas}) cannot exceed "
                f"INGRESS_MAX_REPLICAS ({self.max_replicas})."
            )
        return self


class WorkerSettings(BaseSettings):
    """Ray Serve GPU/CPU TTS inference worker deployment configuration."""

    model_config = SettingsConfigDict(
        env_prefix="WORKER_",
        extra="ignore",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    min_replicas: int = Field(default=1, ge=0)
    initial_replicas: int = Field(default=1, ge=0)
    max_replicas: int = Field(default=2, ge=1)
    target_ongoing_requests: int = Field(default=2, ge=1)
    max_ongoing_requests: int = Field(default=4, ge=1)
    max_queued_requests: int = Field(default=20, ge=-1)
    num_gpus: float = Field(default=1.0, ge=0.0)
    num_cpus: float = Field(default=2.0, gt=0.0)
    upscale_delay_s: float = Field(default=10.0, ge=0.0)
    downscale_delay_s: float = Field(default=300.0, ge=0.0)
    downscale_to_zero_delay_s: float | None = Field(default=None, ge=0.0)
    look_back_period_s: float = Field(default=30.0, gt=0.0)
    health_check_period_s: float = Field(default=15.0, gt=0.0)
    health_check_timeout_s: float = Field(default=30.0, gt=0.0)
    graceful_shutdown_timeout_s: float = Field(default=60.0, gt=0.0)
    graceful_shutdown_wait_loop_s: float = Field(default=5.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> WorkerSettings:
        if self.min_replicas > self.max_replicas:
            raise ValueError(
                f"WORKER_MIN_REPLICAS ({self.min_replicas}) cannot exceed "
                f"WORKER_MAX_REPLICAS ({self.max_replicas})."
            )
        return self

    def to_autoscaling_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "min_replicas": self.min_replicas,
            "initial_replicas": self.initial_replicas,
            "max_replicas": self.max_replicas,
            "target_ongoing_requests": self.target_ongoing_requests,
            "look_back_period_s": self.look_back_period_s,
            "upscale_delay_s": self.upscale_delay_s,
            "downscale_delay_s": self.downscale_delay_s,
        }
        if self.min_replicas == 0 and self.downscale_to_zero_delay_s is not None:
            cfg["downscale_to_zero_delay_s"] = self.downscale_to_zero_delay_s
        return cfg


class Settings(BaseSettings):
    """Top-level application settings combining server, security, paths, and sub-configs."""

    model_config = SettingsConfigDict(
        extra="ignore",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    root_dir: Path = Field(default=PACKAGE_ROOT, alias="COSYVOICE_ROOT_DIR")
    serve_host: str = Field(default="0.0.0.0", alias="SERVE_HOST")
    serve_port: int = Field(default=8000, ge=1, le=65535, alias="SERVE_PORT")
    cors_allow_origins: str = Field(default="*", alias="CORS_ALLOW_ORIGINS")
    api_keys: str = Field(default="", alias="COSYVOICE_API_KEYS")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_format: LogFormat = Field(default="console", alias="LOG_FORMAT")
    models_root_dir: Path | None = Field(default=None, alias="COSYVOICE_MODELS_DIR")
    voices_data_dir: Path | None = Field(default=None, alias="COSYVOICE_VOICES_DATA_DIR")

    model: ModelSettings = Field(default_factory=ModelSettings)
    audio: AudioSettings = Field(default_factory=AudioSettings)
    ingress: IngressSettings = Field(default_factory=IngressSettings)
    worker: WorkerSettings = Field(default_factory=WorkerSettings)

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        return value.strip().upper() or "INFO"

    @property
    def resolved_root_dir(self) -> Path:
        return self.root_dir.resolve()

    @property
    def builtin_voices_dir(self) -> Path:
        return self.resolved_root_dir / "assets" / "voices"

    @property
    def custom_voices_dir(self) -> Path:
        if self.voices_data_dir is not None:
            return self.voices_data_dir.resolve()
        return self.resolved_root_dir / "data" / "voices"

    @property
    def pretrained_models_dir(self) -> Path:
        if self.models_root_dir is not None:
            return self.models_root_dir.resolve()
        return self.resolved_root_dir / "pretrained_models"

    @property
    def model_dir(self) -> Path:
        return self.pretrained_models_dir / self.model.model_dir_name

    @property
    def logs_dir(self) -> Path:
        return self.resolved_root_dir / "logs"

    @property
    def cors_origins_list(self) -> list[str]:
        origins = list(_parse_csv(self.cors_allow_origins))
        return origins or ["*"]

    @property
    def api_keys_set(self) -> frozenset[str]:
        return frozenset(_parse_csv(self.api_keys))

    def ensure_runtime_dirs(self) -> None:
        self.pretrained_models_dir.mkdir(parents=True, exist_ok=True)
        self.custom_voices_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.builtin_voices_dir.mkdir(parents=True, exist_ok=True)

    def to_worker_user_config(self) -> dict[str, Any]:
        return {
            "default_voice": self.model.default_voice,
            "speaker_cache_size": self.model.speaker_cache_size,
            "llm_variant": self.model.llm_variant,
        }
