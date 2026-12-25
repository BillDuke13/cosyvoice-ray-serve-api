"""In-memory PyAV + soxr audio decoding, validation, and continuous streaming encoding."""

from cosyvoice_api.audio.decoder import (
    AudioPayloadTooLargeError,
    AudioProcessingError,
    decode_audio_bytes,
    decode_base64_audio,
    sha256_bytes,
)
from cosyvoice_api.audio.encoder import (
    StreamingAudioEncoder,
    build_wav_header,
    encode_audio_buffered,
    float32_to_pcm16_bytes,
    normalize_audio_array,
    validate_audio_tensor,
)
from cosyvoice_api.audio.formats import AudioFormat, StreamFormat

__all__ = [
    "AudioFormat",
    "AudioPayloadTooLargeError",
    "AudioProcessingError",
    "StreamFormat",
    "StreamingAudioEncoder",
    "build_wav_header",
    "decode_audio_bytes",
    "decode_base64_audio",
    "encode_audio_buffered",
    "float32_to_pcm16_bytes",
    "normalize_audio_array",
    "sha256_bytes",
    "validate_audio_tensor",
]
