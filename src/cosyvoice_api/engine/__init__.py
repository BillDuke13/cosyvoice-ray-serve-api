"""Pluggable TTS engine protocol, dual-hub model downloader, and CosyVoice 3.0 engine."""

from cosyvoice_api.engine.cache import CacheStats, SpeakerConditioningCache
from cosyvoice_api.engine.cosyvoice3_engine import (
    CosyVoice3Engine,
    configure_cuda_environment,
    configure_torch_cuda,
    resolve_local_cuda_ordinal,
)
from cosyvoice_api.engine.hub import (
    ensure_model_downloaded,
    model_files_present,
    required_model_files,
)
from cosyvoice_api.engine.protocol import (
    AudioChunk,
    EngineInfo,
    ReferenceAudioPayload,
    SynthesisMode,
    SynthesisRequest,
    TTSEngine,
)

__all__ = [
    "AudioChunk",
    "CacheStats",
    "CosyVoice3Engine",
    "EngineInfo",
    "ReferenceAudioPayload",
    "SpeakerConditioningCache",
    "SynthesisMode",
    "SynthesisRequest",
    "TTSEngine",
    "configure_cuda_environment",
    "configure_torch_cuda",
    "ensure_model_downloaded",
    "model_files_present",
    "required_model_files",
    "resolve_local_cuda_ordinal",
]
