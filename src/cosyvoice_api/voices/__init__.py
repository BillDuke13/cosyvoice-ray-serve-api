"""Voice registry package."""

from cosyvoice_api.voices.store import (
    InvalidVoiceIdError,
    VoiceNotFoundError,
    VoiceProtectedError,
    VoiceRecord,
    VoiceSource,
    VoiceStore,
    VoiceStoreError,
)

__all__ = [
    "InvalidVoiceIdError",
    "VoiceNotFoundError",
    "VoiceProtectedError",
    "VoiceRecord",
    "VoiceSource",
    "VoiceStore",
    "VoiceStoreError",
]
