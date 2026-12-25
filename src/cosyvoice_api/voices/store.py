"""Built-in and custom voice registry with cross-process locking and O(1) cached lookup."""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from filelock import FileLock

from cosyvoice_api.audio.decoder import decode_audio_bytes, sha256_bytes
from cosyvoice_api.engine.protocol import ReferenceAudioPayload

VOICE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")

VoiceSource = Literal["builtin", "custom"]


class VoiceStoreError(Exception):
    """Base error for voice registry operations."""


class VoiceNotFoundError(VoiceStoreError):
    """Raised when a requested voice ID does not exist."""


class VoiceProtectedError(VoiceStoreError):
    """Raised when attempting to overwrite or delete a built-in voice."""


class InvalidVoiceIdError(VoiceStoreError):
    """Raised when a voice ID fails format validation."""


class VoiceLimitExceededError(VoiceStoreError):
    """Raised when the maximum number of registered custom voices has been reached."""


@dataclass(frozen=True, slots=True)
class VoiceRecord:
    voice_id: str
    source: VoiceSource
    audio_path: Path
    content_sha256: str
    reference_text: str | None = None
    description: str | None = None
    created_at: float = 0.0


class VoiceStore:
    """Manages built-in voices under ``assets/voices/`` and custom voices under ``data/voices/``."""

    def __init__(
        self,
        *,
        builtin_dir: Path,
        custom_dir: Path,
        default_voice: str = "qwen",
        max_duration_s: float = 30.0,
        max_custom_voices: int = 256,
    ) -> None:
        self.builtin_dir = builtin_dir
        self.custom_dir = custom_dir
        self.default_voice = default_voice
        self.max_duration_s = max_duration_s
        self.max_custom_voices = max_custom_voices
        self._lock = threading.RLock()
        self._builtin_cache: dict[Path, tuple[int, int, int, VoiceRecord]] = {}
        self.custom_dir.mkdir(parents=True, exist_ok=True)

    def _file_lock(self) -> FileLock:
        self.custom_dir.mkdir(parents=True, exist_ok=True)
        return FileLock(str(self.custom_dir / ".voices.lock"))

    @staticmethod
    def validate_voice_id(voice_id: str) -> str:
        cleaned = voice_id.strip()
        if not VOICE_ID_PATTERN.fullmatch(cleaned):
            raise InvalidVoiceIdError(
                "voice_id must be 1-64 characters matching [a-zA-Z0-9][a-zA-Z0-9_-]*."
            )
        return cleaned

    def _load_builtin_record(self, wav_path: Path) -> VoiceRecord | None:
        voice_id = wav_path.stem
        if not VOICE_ID_PATTERN.fullmatch(voice_id):
            return None
        try:
            wav_stat = wav_path.stat()
        except FileNotFoundError:
            self._builtin_cache.pop(wav_path, None)
            return None

        txt_path = wav_path.with_suffix(".txt")
        try:
            txt_mtime_ns = txt_path.stat().st_mtime_ns
        except FileNotFoundError:
            txt_mtime_ns = -1

        cached = self._builtin_cache.get(wav_path)
        if cached is not None:
            c_mtime, c_size, c_txt_mtime, c_record = cached
            if (
                c_mtime == wav_stat.st_mtime_ns
                and c_size == wav_stat.st_size
                and c_txt_mtime == txt_mtime_ns
            ):
                return c_record

        try:
            raw = wav_path.read_bytes()
            ref_text = txt_path.read_text(encoding="utf-8").strip() if txt_mtime_ns >= 0 else None
        except FileNotFoundError:
            self._builtin_cache.pop(wav_path, None)
            return None

        record = VoiceRecord(
            voice_id=voice_id,
            source="builtin",
            audio_path=wav_path,
            content_sha256=sha256_bytes(raw),
            reference_text=ref_text or None,
            description="Built-in voice prompt",
            created_at=wav_stat.st_mtime,
        )
        self._builtin_cache[wav_path] = (
            wav_stat.st_mtime_ns,
            wav_stat.st_size,
            txt_mtime_ns,
            record,
        )
        return record

    def _scan_builtin(self) -> dict[str, VoiceRecord]:
        records: dict[str, VoiceRecord] = {}
        if not self.builtin_dir.exists():
            return records
        for wav_path in sorted(self.builtin_dir.glob("*.wav")):
            rec = self._load_builtin_record(wav_path)
            if rec is not None:
                records[rec.voice_id] = rec
        return records

    def _builtin_wav_path(self, voice_id: str) -> Path:
        return self.builtin_dir / f"{voice_id}.wav"

    def _custom_meta_path(self, voice_id: str) -> Path:
        return self.custom_dir / f"{voice_id}.json"

    def _custom_audio_path(self, voice_id: str) -> Path:
        return self.custom_dir / f"{voice_id}.audio"

    def _load_custom_record(self, meta_path: Path) -> VoiceRecord | None:
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            voice_id = str(data["voice_id"])
            if not VOICE_ID_PATTERN.fullmatch(voice_id):
                return None
            audio_path = self._custom_audio_path(voice_id)
            if not audio_path.exists():
                return None
            return VoiceRecord(
                voice_id=voice_id,
                source="custom",
                audio_path=audio_path,
                content_sha256=str(data["content_sha256"]),
                reference_text=data.get("reference_text"),
                description=data.get("description"),
                created_at=float(data.get("created_at", 0.0)),
            )
        except Exception:
            return None

    def _scan_custom(self) -> dict[str, VoiceRecord]:
        records: dict[str, VoiceRecord] = {}
        if not self.custom_dir.exists():
            return records
        for meta_path in sorted(self.custom_dir.glob("*.json")):
            rec = self._load_custom_record(meta_path)
            if rec is not None:
                records[rec.voice_id] = rec
        return records

    def list_voices(self) -> list[VoiceRecord]:
        with self._lock:
            combined = self._scan_builtin()
            combined.update(self._scan_custom())
            return sorted(combined.values(), key=lambda r: (r.source != "builtin", r.voice_id))

    def get_voice(self, voice_id: str) -> VoiceRecord:
        cleaned = self.validate_voice_id(voice_id)
        with self._lock:
            meta_path = self._custom_meta_path(cleaned)
            if meta_path.exists():
                custom = self._load_custom_record(meta_path)
                if custom is not None:
                    return custom
            builtin_path = self._builtin_wav_path(cleaned)
            if builtin_path.exists():
                builtin = self._load_builtin_record(builtin_path)
                if builtin is not None:
                    return builtin
        raise VoiceNotFoundError(f"Voice '{cleaned}' not found.")

    def resolve_reference(self, voice_id: str | None) -> tuple[VoiceRecord, ReferenceAudioPayload]:
        """Load a registered voice (or the default voice if omitted) as a ReferenceAudioPayload."""
        target_id = (
            voice_id.strip()
            if isinstance(voice_id, str) and voice_id.strip()
            else self.default_voice
        )
        cleaned = self.validate_voice_id(target_id)
        with self._lock:
            # Prefer custom voices under cross-process FileLock so concurrent register/delete
            # cannot mix old SHA-256 with new bytes or leak FileNotFoundError.
            meta_path = self._custom_meta_path(cleaned)
            if meta_path.exists():
                with self._file_lock():
                    record = self._load_custom_record(meta_path)
                    if record is not None:
                        try:
                            raw_bytes = record.audio_path.read_bytes()
                        except FileNotFoundError:
                            raise VoiceNotFoundError(f"Voice '{cleaned}' not found.") from None
                        digest = sha256_bytes(raw_bytes)
                        payload = ReferenceAudioPayload(
                            raw_bytes=raw_bytes,
                            content_sha256=digest,
                            voice_id=record.voice_id,
                            prompt_text=record.reference_text,
                        )
                        return record, payload

            builtin_path = self._builtin_wav_path(cleaned)
            if builtin_path.exists():
                record = self._load_builtin_record(builtin_path)
                if record is not None:
                    try:
                        raw_bytes = record.audio_path.read_bytes()
                    except FileNotFoundError:
                        raise VoiceNotFoundError(f"Voice '{cleaned}' not found.") from None
                    payload = ReferenceAudioPayload(
                        raw_bytes=raw_bytes,
                        content_sha256=sha256_bytes(raw_bytes),
                        voice_id=record.voice_id,
                        prompt_text=record.reference_text,
                    )
                    return record, payload

        raise VoiceNotFoundError(f"Voice '{cleaned}' not found.")

    def _atomic_write(self, target: Path, data: bytes) -> None:
        fd, tmp_name = tempfile.mkstemp(
            dir=self.custom_dir, prefix=f".{target.name}.", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise

    def register_voice(
        self,
        *,
        voice_id: str,
        raw_audio: bytes,
        reference_text: str | None = None,
        description: str | None = None,
    ) -> VoiceRecord:
        """Validate, decode-verify, and persist a custom voice clip atomically across processes."""
        cleaned_id = self.validate_voice_id(voice_id)

        # Decode-verify audio upfront so corrupt or too-short clips fail at registration time.
        decode_audio_bytes(
            raw_audio,
            max_duration_s=self.max_duration_s,
            target_sample_rates=(16000,),
        )

        with self._lock, self._file_lock():
            if self._builtin_wav_path(cleaned_id).exists():
                raise VoiceProtectedError(f"Built-in voice '{cleaned_id}' cannot be overwritten.")

            meta_path = self._custom_meta_path(cleaned_id)
            if not meta_path.exists():
                existing_count = sum(1 for _ in self.custom_dir.glob("*.json"))
                if existing_count >= self.max_custom_voices:
                    raise VoiceLimitExceededError(
                        f"Maximum custom voice limit ({self.max_custom_voices}) reached."
                    )

            digest = sha256_bytes(raw_audio)
            now = time.time()
            audio_path = self._custom_audio_path(cleaned_id)

            cleaned_ref = (
                reference_text.strip()
                if isinstance(reference_text, str) and reference_text.strip()
                else None
            )
            cleaned_desc = (
                description.strip()
                if isinstance(description, str) and description.strip()
                else None
            )
            meta_payload = {
                "voice_id": cleaned_id,
                "content_sha256": digest,
                "reference_text": cleaned_ref,
                "description": cleaned_desc,
                "created_at": now,
            }
            meta_bytes = json.dumps(meta_payload, ensure_ascii=False, indent=2).encode("utf-8")

            self._atomic_write(audio_path, raw_audio)
            self._atomic_write(meta_path, meta_bytes)

            return VoiceRecord(
                voice_id=cleaned_id,
                source="custom",
                audio_path=audio_path,
                content_sha256=digest,
                reference_text=cleaned_ref,
                description=cleaned_desc,
                created_at=now,
            )

    def delete_voice(self, voice_id: str) -> None:
        cleaned_id = self.validate_voice_id(voice_id)
        with self._lock, self._file_lock():
            if self._builtin_wav_path(cleaned_id).exists():
                raise VoiceProtectedError(f"Built-in voice '{cleaned_id}' cannot be deleted.")
            meta_path = self._custom_meta_path(cleaned_id)
            audio_path = self._custom_audio_path(cleaned_id)
            if not meta_path.exists() and not audio_path.exists():
                raise VoiceNotFoundError(f"Custom voice '{cleaned_id}' not found.")
            meta_path.unlink(missing_ok=True)
            audio_path.unlink(missing_ok=True)
