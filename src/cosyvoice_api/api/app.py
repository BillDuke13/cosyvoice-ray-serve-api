"""FastAPI application factory assembling middleware, error handlers, and all v1 routers."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from cosyvoice_api import __version__
from cosyvoice_api.api.routes.openai import build_openai_router
from cosyvoice_api.api.routes.ops import build_ops_router
from cosyvoice_api.api.routes.tts import build_tts_router
from cosyvoice_api.api.routes.voices import build_voices_router
from cosyvoice_api.api.routes.websocket import build_websocket_router
from cosyvoice_api.config import Settings
from cosyvoice_api.observability import request_id_var
from cosyvoice_api.serve.client import WorkerClient
from cosyvoice_api.voices.store import VoiceStore

logger = structlog.get_logger(__name__)


def _error_type_for_status(status_code: int) -> str:
    if status_code == 401:
        return "authentication_error"
    if status_code == 403:
        return "permission_error"
    if status_code == 404:
        return "not_found_error"
    if status_code == 413:
        return "payload_too_large"
    if status_code == 422:
        return "validation_error"
    if status_code >= 500:
        return "server_error"
    return "invalid_request_error"


def create_fastapi_app(
    *,
    worker: WorkerClient,
    settings: Settings,
    voice_store: VoiceStore | None = None,
) -> FastAPI:
    """Build a complete FastAPI ASGI application decoupled from Ray Serve."""
    store = voice_store or VoiceStore(
        builtin_dir=settings.builtin_voices_dir,
        custom_dir=settings.custom_voices_dir,
        default_voice=settings.model.default_voice,
        max_duration_s=settings.audio.max_reference_duration_s,
    )

    app = FastAPI(
        title="CosyVoice 3.0 Ray Serve API",
        version=__version__,
        description=(
            "OpenAI-compatible, multi-format streaming, and bidirectional WebSocket "
            "TTS API powered by CosyVoice 3.0 and Ray Serve."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_id_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_var.set(req_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            request_id_var.reset(token)

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "message": str(exc.detail),
                    "type": _error_type_for_status(exc.status_code),
                    "code": str(exc.status_code),
                }
            },
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first_err = exc.errors()[0] if exc.errors() else {"msg": "Validation error"}
        loc = ".".join(str(part) for part in first_err.get("loc", ()))
        msg = (
            f"{loc}: {first_err.get('msg', 'Invalid value')}" if loc else str(first_err.get("msg"))
        )
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": msg,
                    "type": "validation_error",
                    "code": "422",
                }
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.error("unhandled_http_exception", error=str(exc), exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "message": "Internal server error.",
                    "type": "server_error",
                    "code": "500",
                }
            },
        )

    app.include_router(build_ops_router(worker=worker, voice_store=store, settings=settings))
    app.include_router(build_openai_router(worker=worker, voice_store=store, settings=settings))
    app.include_router(build_tts_router(worker=worker, voice_store=store, settings=settings))
    app.include_router(build_voices_router(worker=worker, voice_store=store, settings=settings))
    app.include_router(build_websocket_router(worker=worker, voice_store=store, settings=settings))

    app.state.settings = settings
    app.state.voice_store = store
    app.state.worker = worker
    return app
