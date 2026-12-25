"""CosyVoice 3.0 native /v1/tts/* synthesis endpoints."""

from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from cosyvoice_api.api.auth import build_auth_dependency
from cosyvoice_api.api.prompts import format_instruction, format_prompt_text
from cosyvoice_api.api.schemas import InstructTTSRequest
from cosyvoice_api.api.streaming import (
    build_synthesis_http_response,
    make_inline_reference,
    read_upload_bounded,
)
from cosyvoice_api.audio.formats import AudioFormat
from cosyvoice_api.config import MAX_TTS_SPEED, MIN_TTS_SPEED, Settings
from cosyvoice_api.engine.protocol import SynthesisMode, SynthesisRequest
from cosyvoice_api.observability import request_id_var
from cosyvoice_api.serve.client import WorkerClient
from cosyvoice_api.voices.store import InvalidVoiceIdError, VoiceNotFoundError, VoiceStore

MAX_TEXT_CHARS = 10_000
MAX_REFERENCE_TEXT_CHARS = 2000
MAX_SEED = 2**31 - 1


def _validate_text(value: str, field_name: str, *, max_length: int) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail=f"Field '{field_name}' must not be blank.")
    if len(cleaned) > max_length:
        raise HTTPException(
            status_code=400,
            detail=f"Field '{field_name}' exceeds maximum length of {max_length} characters.",
        )
    return cleaned


def _validate_speed(speed: float) -> float:
    if not MIN_TTS_SPEED <= speed <= MAX_TTS_SPEED:
        raise HTTPException(
            status_code=400,
            detail=f"Field 'speed' must be between {MIN_TTS_SPEED:g} and {MAX_TTS_SPEED:g}.",
        )
    return speed


def _validate_seed(seed: int | None) -> int | None:
    if seed is not None and not (0 <= seed <= MAX_SEED):
        raise HTTPException(
            status_code=400,
            detail=f"Field 'seed' must be between 0 and {MAX_SEED}.",
        )
    return seed


def build_tts_router(
    *,
    worker: WorkerClient,
    voice_store: VoiceStore,
    settings: Settings,
) -> APIRouter:
    auth_dep = Depends(build_auth_dependency(settings.api_keys_set))
    router = APIRouter(prefix="/v1/tts", tags=["CosyVoice3 Native TTS"], dependencies=[auth_dep])

    @router.post("/zero-shot")
    async def tts_zero_shot(
        text: Annotated[str, Form(...)],
        reference_text: Annotated[str, Form(...)],
        reference_audio: Annotated[UploadFile, File(...)],
        response_format: Annotated[AudioFormat, Form()] = AudioFormat.MP3,
        speed: Annotated[float, Form()] = 1.0,
        stream: Annotated[bool, Form()] = False,
        seed: Annotated[int | None, Form()] = None,
    ) -> Response:
        cleaned_text = _validate_text(text, "text", max_length=MAX_TEXT_CHARS)
        cleaned_ref_text = _validate_text(
            reference_text, "reference_text", max_length=MAX_REFERENCE_TEXT_CHARS
        )
        validated_speed = _validate_speed(speed)
        validated_seed = _validate_seed(seed)
        raw_audio = await read_upload_bounded(
            reference_audio,
            max_bytes=settings.audio.max_reference_audio_bytes,
            field_name="reference_audio",
        )
        reference = await asyncio.to_thread(
            make_inline_reference, raw_audio, prompt_text=cleaned_ref_text
        )
        synth_req = SynthesisRequest(
            mode=SynthesisMode.ZERO_SHOT,
            text=cleaned_text,
            reference=reference,
            prompt_text=format_prompt_text(cleaned_ref_text),
            speed=validated_speed,
            stream=stream,
            seed=validated_seed,
            request_id=request_id_var.get(),
        )
        return await build_synthesis_http_response(
            worker=worker,
            settings=settings,
            request=synth_req,
            audio_format=response_format,
            endpoint_label="/v1/tts/zero-shot",
        )

    @router.post("/cross-lingual")
    async def tts_cross_lingual(
        text: Annotated[str, Form(...)],
        reference_audio: Annotated[UploadFile, File(...)],
        response_format: Annotated[AudioFormat, Form()] = AudioFormat.MP3,
        speed: Annotated[float, Form()] = 1.0,
        stream: Annotated[bool, Form()] = False,
        seed: Annotated[int | None, Form()] = None,
    ) -> Response:
        cleaned_text = _validate_text(text, "text", max_length=MAX_TEXT_CHARS)
        validated_speed = _validate_speed(speed)
        validated_seed = _validate_seed(seed)
        raw_audio = await read_upload_bounded(
            reference_audio,
            max_bytes=settings.audio.max_reference_audio_bytes,
            field_name="reference_audio",
        )
        reference = await asyncio.to_thread(make_inline_reference, raw_audio)
        synth_req = SynthesisRequest(
            mode=SynthesisMode.CROSS_LINGUAL,
            text=cleaned_text,
            reference=reference,
            speed=validated_speed,
            stream=stream,
            seed=validated_seed,
            request_id=request_id_var.get(),
        )
        return await build_synthesis_http_response(
            worker=worker,
            settings=settings,
            request=synth_req,
            audio_format=response_format,
            endpoint_label="/v1/tts/cross-lingual",
        )

    @router.post("/instruct")
    async def tts_instruct(payload: InstructTTSRequest) -> Response:
        try:
            _, reference = await asyncio.to_thread(voice_store.resolve_reference, payload.voice)
        except InvalidVoiceIdError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except VoiceNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

        synth_req = SynthesisRequest(
            mode=SynthesisMode.INSTRUCT,
            text=payload.text,
            reference=reference,
            instruction=format_instruction(payload.instruction),
            speed=payload.speed,
            stream=payload.stream,
            seed=payload.seed,
            request_id=request_id_var.get(),
        )
        return await build_synthesis_http_response(
            worker=worker,
            settings=settings,
            request=synth_req,
            audio_format=payload.response_format,
            endpoint_label="/v1/tts/instruct",
        )

    @router.post("/voice-conversion")
    async def tts_voice_conversion(
        source_audio: Annotated[UploadFile, File(...)],
        voice: Annotated[str | None, Form()] = None,
        reference_audio: Annotated[UploadFile | None, File()] = None,
        response_format: Annotated[AudioFormat, Form()] = AudioFormat.MP3,
        speed: Annotated[float, Form()] = 1.0,
        stream: Annotated[bool, Form()] = False,
    ) -> Response:
        validated_speed = _validate_speed(speed)
        source_bytes = await read_upload_bounded(
            source_audio,
            max_bytes=settings.audio.max_reference_audio_bytes,
            field_name="source_audio",
        )
        if reference_audio is not None:
            ref_bytes = await read_upload_bounded(
                reference_audio,
                max_bytes=settings.audio.max_reference_audio_bytes,
                field_name="reference_audio",
            )
            reference = await asyncio.to_thread(make_inline_reference, ref_bytes)
        else:
            try:
                _, reference = await asyncio.to_thread(voice_store.resolve_reference, voice)
            except InvalidVoiceIdError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from None
            except VoiceNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from None

        synth_req = SynthesisRequest(
            mode=SynthesisMode.VOICE_CONVERSION,
            reference=reference,
            source_audio_bytes=source_bytes,
            speed=validated_speed,
            stream=stream,
            request_id=request_id_var.get(),
        )
        return await build_synthesis_http_response(
            worker=worker,
            settings=settings,
            request=synth_req,
            audio_format=response_format,
            endpoint_label="/v1/tts/voice-conversion",
        )

    return router
