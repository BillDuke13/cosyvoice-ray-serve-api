"""Voice registry CRUD routes (/v1/voices)."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from cosyvoice_api.api.auth import build_auth_dependency
from cosyvoice_api.api.schemas import VoiceDeleteResponse, VoiceInfo, VoiceListResponse
from cosyvoice_api.api.streaming import read_upload_bounded
from cosyvoice_api.audio.decoder import AudioProcessingError
from cosyvoice_api.config import Settings
from cosyvoice_api.serve.client import WorkerClient
from cosyvoice_api.voices.store import (
    InvalidVoiceIdError,
    VoiceLimitExceededError,
    VoiceNotFoundError,
    VoiceProtectedError,
    VoiceRecord,
    VoiceStore,
)

MAX_VOICE_REF_TEXT_CHARS = 2000
MAX_VOICE_DESC_CHARS = 500


def _to_voice_info(rec: VoiceRecord) -> VoiceInfo:
    return VoiceInfo(
        voice_id=rec.voice_id,
        source=rec.source,
        has_reference_text=bool(rec.reference_text),
        reference_text=rec.reference_text,
        description=rec.description,
        content_sha256=rec.content_sha256,
        created_at=rec.created_at,
    )


def build_voices_router(
    *,
    worker: WorkerClient,
    voice_store: VoiceStore,
    settings: Settings,
) -> APIRouter:
    auth_dep = Depends(build_auth_dependency(settings.api_keys_set))
    router = APIRouter(prefix="/v1/voices", tags=["Voices"], dependencies=[auth_dep])

    @router.get("", response_model=VoiceListResponse)
    async def list_voices() -> VoiceListResponse:
        records = await asyncio.to_thread(voice_store.list_voices)
        return VoiceListResponse(
            voices=[_to_voice_info(rec) for rec in records],
            default_voice=voice_store.default_voice,
        )

    @router.post("", response_model=VoiceInfo, status_code=status.HTTP_201_CREATED)
    async def register_voice(
        voice_id: Annotated[str, Form(...)],
        reference_audio: Annotated[UploadFile, File(...)],
        reference_text: Annotated[str | None, Form()] = None,
        description: Annotated[str | None, Form()] = None,
    ) -> VoiceInfo:
        if reference_text is not None and len(reference_text) > MAX_VOICE_REF_TEXT_CHARS:
            raise HTTPException(
                status_code=400,
                detail=f"Field 'reference_text' exceeds max length ({MAX_VOICE_REF_TEXT_CHARS}).",
            )
        if description is not None and len(description) > MAX_VOICE_DESC_CHARS:
            raise HTTPException(
                status_code=400,
                detail=f"Field 'description' exceeds max length ({MAX_VOICE_DESC_CHARS}).",
            )

        raw_audio = await read_upload_bounded(
            reference_audio,
            max_bytes=settings.audio.max_reference_audio_bytes,
            field_name="reference_audio",
        )
        try:
            record = await asyncio.to_thread(
                voice_store.register_voice,
                voice_id=voice_id,
                raw_audio=raw_audio,
                reference_text=reference_text,
                description=description,
            )
        except (InvalidVoiceIdError, VoiceLimitExceededError, AudioProcessingError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except VoiceProtectedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

        # Best-effort eviction in case an existing custom voice ID was replaced
        with contextlib.suppress(Exception):
            await worker.evict_voice_cache(record.voice_id)
        return _to_voice_info(record)

    @router.delete("/{voice_id}", response_model=VoiceDeleteResponse)
    async def delete_voice(voice_id: str) -> VoiceDeleteResponse:
        try:
            await asyncio.to_thread(voice_store.delete_voice, voice_id)
        except InvalidVoiceIdError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except VoiceProtectedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except VoiceNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

        evicted = 0
        with contextlib.suppress(Exception):
            evicted = await worker.evict_voice_cache(voice_id)
        return VoiceDeleteResponse(voice_id=voice_id, deleted=True, evicted_cache_entries=evicted)

    return router
