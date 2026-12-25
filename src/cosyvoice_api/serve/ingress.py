"""Ray Serve CPU HTTP/WebSocket ingress deployment (CosyVoiceIngress).

Uses Ray Serve 2.61's late-bound ``@serve.ingress()`` + ``__serve_build_asgi_app__`` pattern
so FastAPI, Pydantic v2 models, middleware, and telemetry are constructed on the replica
without cloudpickle serialization overhead or Python 3.14 annotation issues.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from ray import serve

from cosyvoice_api.api.app import create_fastapi_app
from cosyvoice_api.config import Settings
from cosyvoice_api.observability import configure_logging
from cosyvoice_api.serve.client import RayWorkerClient, WorkerClient
from cosyvoice_api.voices.store import VoiceStore


@serve.ingress()
class CosyVoiceIngressImpl:
    """Lightweight CPU HTTP/WebSocket ingress delegating synthesis to CosyVoiceWorker."""

    def __init__(
        self,
        worker_handle: Any,
        *,
        settings: Settings | None = None,
        settings_overrides: dict[str, Any] | None = None,
        worker_client: WorkerClient | None = None,
    ) -> None:
        if settings is not None:
            self.settings = settings
        elif settings_overrides:
            self.settings = Settings.model_validate(settings_overrides)
        else:
            self.settings = Settings()
        self.settings.ensure_runtime_dirs(include_models=False, include_voices=True)
        configure_logging(self.settings)

        self.voice_store = VoiceStore(
            builtin_dir=self.settings.builtin_voices_dir,
            custom_dir=self.settings.custom_voices_dir,
            default_voice=self.settings.model.default_voice,
            max_duration_s=self.settings.audio.max_reference_duration_s,
            max_custom_voices=self.settings.audio.max_custom_voices,
        )
        self.worker: WorkerClient = worker_client or RayWorkerClient(
            worker_handle,
            settings=self.settings,
        )

    def __serve_build_asgi_app__(self) -> FastAPI:
        return create_fastapi_app(
            worker=self.worker,
            settings=self.settings,
            voice_store=self.voice_store,
        )

    def check_health(self) -> None:
        """Liveness check for the CPU Ingress replica."""
        return None


def create_ingress_deployment(settings: Settings | None = None) -> Any:
    """Create a configured Ray Serve ``CosyVoiceIngress`` CPU deployment."""
    resolved = settings or Settings()
    return serve.deployment(
        name="CosyVoiceIngress",
        autoscaling_config=resolved.ingress.to_autoscaling_config(),
        ray_actor_options={"num_cpus": resolved.ingress.num_cpus, "num_gpus": 0},
        health_check_period_s=resolved.ingress.health_check_period_s,
        health_check_timeout_s=resolved.ingress.health_check_timeout_s,
        max_ongoing_requests=resolved.ingress.max_ongoing_requests,
        max_queued_requests=resolved.ingress.max_queued_requests,
        graceful_shutdown_timeout_s=resolved.ingress.graceful_shutdown_timeout_s,
    )(CosyVoiceIngressImpl)
