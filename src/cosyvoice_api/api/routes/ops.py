"""Operational routes: /v1/health, /v1/ready, /v1/config, and /metrics."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Literal

import structlog
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, Response

from cosyvoice_api import __version__
from cosyvoice_api.api.auth import build_auth_dependency
from cosyvoice_api.api.schemas import ConfigResponse, HealthResponse, ReadyResponse
from cosyvoice_api.audio.formats import AudioFormat
from cosyvoice_api.config import Settings
from cosyvoice_api.observability import render_prometheus_metrics
from cosyvoice_api.serve.client import WorkerClient
from cosyvoice_api.voices.store import VoiceStore

logger = structlog.get_logger(__name__)


def _utc_iso() -> str:
    return datetime.now(UTC).isoformat()


def build_ops_router(
    *,
    worker: WorkerClient,
    voice_store: VoiceStore,
    settings: Settings,
) -> APIRouter:
    router = APIRouter(tags=["Operations"])
    auth_dep = Depends(build_auth_dependency(settings.api_keys_set))

    @router.get("/v1/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__, timestamp=_utc_iso())

    @router.get("/v1/ready", response_model=ReadyResponse)
    async def ready() -> Response:
        try:
            status_map = await worker.health()
        except Exception as exc:
            logger.warning("worker_readiness_check_failed", error=str(exc))
            body = ReadyResponse(
                status="unhealthy",
                worker_ready=False,
                device="unknown",
                model_variant=settings.model.llm_variant,
                precision=settings.model.precision,
                timestamp=_utc_iso(),
            )
            return JSONResponse(content=body.model_dump(), status_code=503)

        is_ready = bool(status_map.get("ready", False))
        state = str(status_map.get("state", "unhealthy"))
        resolved_status: Literal["ready", "scaled_to_zero", "unhealthy"] = (
            "scaled_to_zero"
            if state == "scaled_to_zero"
            else ("ready" if is_ready else "unhealthy")
        )
        body = ReadyResponse(
            status=resolved_status,
            worker_ready=is_ready,
            device=str(status_map.get("device", "unknown")),
            model_variant=str(status_map.get("model_variant", settings.model.llm_variant)),
            precision=str(status_map.get("precision", settings.model.precision)),
            timestamp=_utc_iso(),
        )
        return JSONResponse(
            content=body.model_dump(),
            status_code=200 if is_ready else 503,
        )

    @router.get("/v1/config", response_model=ConfigResponse, dependencies=[auth_dep])
    async def get_config() -> ConfigResponse:
        info = await worker.info()
        records = await asyncio.to_thread(voice_store.list_voices)
        voices = [v.voice_id for v in records]
        return ConfigResponse(
            version=__version__,
            engine_name=info.engine_name,
            model_family=info.model_family,
            model_id=info.model_id,
            model_variant=info.model_variant,
            model_source=str(info.extra.get("model_source", settings.model.model_source)),
            device=info.device,
            precision=info.precision,
            sample_rate=info.sample_rate,
            reference_sample_rate=settings.audio.reference_sample_rate,
            default_voice=voice_store.default_voice,
            available_voices=voices,
            supported_formats=[fmt.value for fmt in AudioFormat],
            speaker_cache={
                "entries": info.speaker_cache_entries,
                "hits": info.speaker_cache_hits,
                "misses": info.speaker_cache_misses,
                "maxsize": info.speaker_cache_maxsize,
            },
            topology={
                "architecture": "decoupled-ingress-worker",
                "ingress_replicas": {
                    "min": settings.ingress.min_replicas,
                    "max": settings.ingress.max_replicas,
                },
                "worker_replicas": {
                    "min": settings.worker.min_replicas,
                    "max": settings.worker.max_replicas,
                    "scale_to_zero": settings.worker.min_replicas == 0
                    or bool(info.extra.get("scaled_to_zero", False)),
                    "num_gpus": settings.worker.num_gpus,
                },
            },
        )

    @router.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        payload, content_type = render_prometheus_metrics()
        return Response(content=payload, media_type=content_type)

    return router
