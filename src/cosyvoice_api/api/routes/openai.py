"""OpenAI-compatible TTS and model listing routes (/v1/audio/speech, /v1/models)."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response

from cosyvoice_api.api.auth import build_auth_dependency
from cosyvoice_api.api.prompts import format_instruction, format_prompt_text
from cosyvoice_api.api.schemas import ModelListResponse, ModelObject, OpenAISpeechRequest
from cosyvoice_api.api.streaming import build_synthesis_http_response, make_inline_reference
from cosyvoice_api.audio.decoder import AudioProcessingError, decode_base64_audio
from cosyvoice_api.config import Settings
from cosyvoice_api.engine.protocol import SynthesisMode, SynthesisRequest
from cosyvoice_api.observability import request_id_var
from cosyvoice_api.serve.client import WorkerClient
from cosyvoice_api.voices.store import (
    InvalidVoiceIdError,
    VoiceNotFoundError,
    VoiceStore,
)

_MODEL_CREATED_TS = int(time.time())


def build_openai_router(
    *,
    worker: WorkerClient,
    voice_store: VoiceStore,
    settings: Settings,
) -> APIRouter:
    auth_dep = Depends(build_auth_dependency(settings.api_keys_set))
    router = APIRouter(prefix="/v1", tags=["OpenAI Compatible"], dependencies=[auth_dep])

    @router.get("/models", response_model=ModelListResponse)
    async def list_models() -> ModelListResponse:
        info = await worker.info()
        meta: dict[str, Any] = {
            "model_family": info.model_family,
            "active_variant": info.model_variant,
            "sample_rate": info.sample_rate,
            "engine": info.engine_name,
        }
        ids = [
            "cosyvoice3",
            f"cosyvoice3-{info.model_variant}",
            settings.model.model_id,
        ]
        unique_ids = list(dict.fromkeys(ids))
        return ModelListResponse(
            data=[
                ModelObject(id=model_id, created=_MODEL_CREATED_TS, metadata=meta)
                for model_id in unique_ids
            ]
        )

    @router.post("/audio/speech")
    async def create_speech(payload: OpenAISpeechRequest, _request: Request) -> Response:
        req_id = request_id_var.get()
        instructions = payload.instructions.strip() if payload.instructions else None
        ref_text = payload.ref_text.strip() if payload.ref_text else None

        if payload.ref_audio is not None:
            try:
                raw_audio = decode_base64_audio(
                    payload.ref_audio,
                    max_bytes=settings.audio.max_reference_audio_bytes,
                )
            except AudioProcessingError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from None
            reference = make_inline_reference(raw_audio, prompt_text=ref_text)
        else:
            try:
                record, reference = voice_store.resolve_reference(payload.voice)
            except InvalidVoiceIdError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from None
            except VoiceNotFoundError as exc:
                available = [v.voice_id for v in voice_store.list_voices()]
                raise HTTPException(
                    status_code=404,
                    detail=f"{exc} Available voices: {available}",
                ) from None
            if ref_text is None and record.reference_text:
                ref_text = record.reference_text

        if instructions:
            synth_req = SynthesisRequest(
                mode=SynthesisMode.INSTRUCT,
                text=payload.input,
                reference=reference,
                instruction=format_instruction(instructions),
                speed=payload.speed,
                stream=payload.stream,
                seed=payload.seed,
                request_id=req_id,
            )
        elif ref_text:
            synth_req = SynthesisRequest(
                mode=SynthesisMode.ZERO_SHOT,
                text=payload.input,
                reference=reference,
                prompt_text=format_prompt_text(ref_text),
                speed=payload.speed,
                stream=payload.stream,
                seed=payload.seed,
                request_id=req_id,
            )
        else:
            synth_req = SynthesisRequest(
                mode=SynthesisMode.CROSS_LINGUAL,
                text=format_prompt_text(payload.input),
                reference=reference,
                speed=payload.speed,
                stream=payload.stream,
                seed=payload.seed,
                request_id=req_id,
            )

        return await build_synthesis_http_response(
            worker=worker,
            settings=settings,
            request=synth_req,
            audio_format=payload.response_format,
            endpoint_label="/v1/audio/speech",
            stream_format=payload.stream_format,
        )

    return router
