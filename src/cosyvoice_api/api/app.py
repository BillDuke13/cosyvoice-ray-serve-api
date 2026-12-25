"""FastAPI application factory assembling middleware, error handlers, and all v1 routers."""

from __future__ import annotations

import re
import uuid
from typing import Any

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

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

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_EXPOSED_CORS_HEADERS = [
    "X-Request-ID",
    "X-Audio-Sample-Rate",
    "X-Audio-Format",
    "X-Audio-Duration-Seconds",
]


class _PayloadTooLargeError(BaseException):
    """Internal sentinel raised when an incoming HTTP body exceeds ``max_body_bytes``.

    Inherits from ``BaseException`` so FastAPI and ``python-multipart`` body parsers
    cannot swallow it into HTTP 400 before ``RequestContextAndSizeLimitMiddleware``
    converts it into an HTTP 413 response.
    """


def _sanitize_request_id(raw: str | None) -> str:
    if raw and _REQUEST_ID_RE.fullmatch(raw.strip()):
        return raw.strip()
    return uuid.uuid4().hex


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
    if status_code == 503:
        return "service_unavailable"
    if status_code >= 500:
        return "server_error"
    return "invalid_request_error"


class RequestContextAndSizeLimitMiddleware:
    """Pure ASGI middleware providing validated X-Request-ID, pre-parse body limits, and 500 tags.

    Mounted inside ``CORSMiddleware`` so 413 and 500 JSON error envelopes still receive CORS
    headers and correlated ``X-Request-ID`` headers.
    """

    def __init__(self, app: ASGIApp, *, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        raw_headers = dict(scope.get("headers") or ())
        incoming_id = raw_headers.get(b"x-request-id")
        req_id = _sanitize_request_id(
            incoming_id.decode("latin-1", errors="ignore") if incoming_id else None
        )
        token = request_id_var.set(req_id)

        # Enforce Content-Length limit before FastAPI/python-multipart touches the body.
        content_len_raw = raw_headers.get(b"content-length")
        if content_len_raw is not None:
            try:
                content_len = int(content_len_raw.decode("ascii").strip())
            except ValueError:
                content_len = -1
            if content_len > self.max_body_bytes:
                response = JSONResponse(
                    status_code=413,
                    content={
                        "error": {
                            "message": (
                                f"Request payload exceeds maximum allowed size of "
                                f"{self.max_body_bytes} bytes."
                            ),
                            "type": "payload_too_large",
                            "code": "413",
                        }
                    },
                    headers={"X-Request-ID": req_id},
                )
                try:
                    await response(scope, receive, send)
                finally:
                    request_id_var.reset(token)
                return

        bytes_seen = 0
        response_started = False

        async def _bounded_receive() -> Message:
            nonlocal bytes_seen
            message = await receive()
            if message["type"] == "http.request":
                body = message.get("body", b"")
                bytes_seen += len(body)
                if bytes_seen > self.max_body_bytes:
                    raise _PayloadTooLargeError()
            return message

        async def _send_with_request_id(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                headers = list(message.get("headers") or ())
                if not any(k.lower() == b"x-request-id" for k, _ in headers):
                    headers.append((b"x-request-id", req_id.encode("ascii")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, _bounded_receive, _send_with_request_id)
        except _PayloadTooLargeError:
            if response_started:
                raise
            resp_413 = JSONResponse(
                status_code=413,
                content={
                    "error": {
                        "message": (
                            f"Request payload exceeds maximum allowed size of "
                            f"{self.max_body_bytes} bytes."
                        ),
                        "type": "payload_too_large",
                        "code": "413",
                    }
                },
                headers={"X-Request-ID": req_id},
            )
            await resp_413(scope, receive, send)
        except Exception as exc:
            logger.error("unhandled_http_exception", error=str(exc), exc_info=True)
            if response_started:
                raise
            resp_500 = JSONResponse(
                status_code=500,
                content={
                    "error": {
                        "message": "Internal server error.",
                        "type": "server_error",
                        "code": "500",
                    }
                },
                headers={"X-Request-ID": req_id},
            )
            await resp_500(scope, receive, send)
        finally:
            request_id_var.reset(token)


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
        max_custom_voices=settings.audio.max_custom_voices,
    )

    app = FastAPI(
        title="CosyVoice 3.0 Ray Serve API",
        version=__version__,
        description=(
            "OpenAI-compatible, multi-format streaming, and bidirectional WebSocket "
            "TTS API powered by CosyVoice 3.0 and Ray Serve."
        ),
    )

    # Inner middleware runs inside CORSMiddleware so 413/500 responses still receive CORS headers.
    app.add_middleware(
        RequestContextAndSizeLimitMiddleware,
        max_body_bytes=settings.max_http_request_bytes,
    )

    cors_origins = settings.cors_origins_list
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=_EXPOSED_CORS_HEADERS,
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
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
        first_err: dict[str, Any] = exc.errors()[0] if exc.errors() else {"msg": "Validation error"}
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

    app.include_router(build_ops_router(worker=worker, voice_store=store, settings=settings))
    app.include_router(build_openai_router(worker=worker, voice_store=store, settings=settings))
    app.include_router(build_tts_router(worker=worker, voice_store=store, settings=settings))
    app.include_router(build_voices_router(worker=worker, voice_store=store, settings=settings))
    app.include_router(build_websocket_router(worker=worker, voice_store=store, settings=settings))

    app.state.settings = settings
    app.state.voice_store = store
    app.state.worker = worker
    return app
