"""Structured logging (structlog) and Prometheus telemetry."""

from __future__ import annotations

import logging
import sys
from contextvars import ContextVar

import structlog
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from cosyvoice_api.config import Settings

request_id_var: ContextVar[str] = ContextVar("request_id", default="")

REQUESTS_TOTAL = Counter(
    "cosyvoice_requests_total",
    "Total HTTP and WebSocket synthesis/API requests.",
    labelnames=("endpoint", "mode", "audio_format", "status"),
)

REQUEST_DURATION_SECONDS = Histogram(
    "cosyvoice_request_duration_seconds",
    "End-to-end synthesis request duration in seconds.",
    labelnames=("endpoint", "mode", "stream"),
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)

TTFB_SECONDS = Histogram(
    "cosyvoice_ttfb_seconds",
    "Time to first synthesized audio chunk in seconds.",
    labelnames=("mode", "stream"),
    buckets=(0.05, 0.1, 0.15, 0.25, 0.5, 1.0, 2.0, 5.0, 15.0),
)

RTF_HISTOGRAM = Histogram(
    "cosyvoice_rtf",
    "Real-Time Factor (processing time / generated audio duration).",
    labelnames=("mode",),
    buckets=(0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0),
)

AUDIO_DURATION_SECONDS = Histogram(
    "cosyvoice_audio_duration_seconds",
    "Synthesized audio duration per request in seconds.",
    labelnames=("mode",),
    buckets=(0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 90.0),
)

ACTIVE_STREAMS = Gauge(
    "cosyvoice_active_streams",
    "Number of active streaming HTTP/WebSocket synthesis sessions.",
)


def _inject_request_id(
    _logger: object,
    _method_name: str,
    event_dict: structlog.typing.EventDict,
) -> structlog.typing.EventDict:
    req_id = request_id_var.get()
    if req_id:
        event_dict.setdefault("request_id", req_id)
    return event_dict


def configure_logging(settings: Settings) -> None:
    """Configure structlog and stdlib logging idempotently for console or JSON output."""
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    shared_processors: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        _inject_request_id,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    renderer: structlog.typing.Processor = (
        structlog.processors.JSONRenderer()
        if settings.log_format == "json"
        else structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty())
    )

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    root.addHandler(handler)


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Return latest Prometheus text payload and content-type."""
    return generate_latest(), CONTENT_TYPE_LATEST
