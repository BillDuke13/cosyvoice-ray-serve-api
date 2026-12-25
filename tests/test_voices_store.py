"""Tests for VoiceStore CRUD, built-in protection, and real bundled voice verification."""

from __future__ import annotations

from pathlib import Path

import pytest

from cosyvoice_api.audio.decoder import AudioProcessingError
from cosyvoice_api.voices.store import (
    InvalidVoiceIdError,
    VoiceNotFoundError,
    VoiceProtectedError,
    VoiceStore,
)
from tests.conftest import make_wav_bytes


def test_voice_store_builtin_discovery_and_custom_lifecycle(tmp_path: Path) -> None:
    builtin_dir = tmp_path / "assets" / "voices"
    custom_dir = tmp_path / "data" / "voices"
    builtin_dir.mkdir(parents=True)
    (builtin_dir / "qwen.wav").write_bytes(make_wav_bytes(duration_s=0.4))

    store = VoiceStore(builtin_dir=builtin_dir, custom_dir=custom_dir)

    voices = store.list_voices()
    assert [v.voice_id for v in voices] == ["qwen"]
    assert voices[0].source == "builtin"

    # Cannot overwrite or delete built-in voice
    with pytest.raises(VoiceProtectedError):
        store.register_voice(voice_id="qwen", raw_audio=make_wav_bytes(duration_s=0.3))
    with pytest.raises(VoiceProtectedError):
        store.delete_voice("qwen")

    # Rejects path traversal / invalid IDs
    for bad_id in ("../evil", "a/b", "", "-leading", "space name"):
        with pytest.raises(InvalidVoiceIdError):
            store.validate_voice_id(bad_id)

    # Rejects corrupt audio on registration
    with pytest.raises(AudioProcessingError):
        store.register_voice(voice_id="bad_clip", raw_audio=b"not audio")

    # Register valid custom voice
    rec = store.register_voice(
        voice_id="alice_01",
        raw_audio=make_wav_bytes(duration_s=0.3),
        reference_text="Hello from Alice.",
        description="Warm narrator",
    )
    assert rec.voice_id == "alice_01"
    assert rec.source == "custom"
    assert rec.reference_text == "Hello from Alice."

    resolved_rec, payload = store.resolve_reference("alice_01")
    assert resolved_rec.voice_id == "alice_01"
    assert payload.voice_id == "alice_01"
    assert payload.prompt_text == "Hello from Alice."

    # Delete custom voice
    store.delete_voice("alice_01")
    with pytest.raises(VoiceNotFoundError):
        store.get_voice("alice_01")


def test_real_bundled_qwen_wav_decodes_cleanly(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    builtin_dir = repo_root / "assets" / "voices"
    assert (builtin_dir / "qwen.wav").exists()

    store = VoiceStore(builtin_dir=builtin_dir, custom_dir=tmp_path / "custom")
    rec, payload = store.resolve_reference("qwen")
    assert rec.voice_id == "qwen"
    assert len(payload.raw_bytes) > 1024
