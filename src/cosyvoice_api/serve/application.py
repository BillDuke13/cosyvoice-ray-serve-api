"""Ray Serve composed application graph binding CosyVoiceIngress -> CosyVoiceWorker."""

from __future__ import annotations

from typing import Any

from cosyvoice_api.config import Settings
from cosyvoice_api.serve.ingress import create_ingress_deployment
from cosyvoice_api.serve.worker import create_worker_deployment


def build_app(settings: Settings | None = None) -> Any:
    """Build the composed Ray Serve Application (CPU Ingress -> GPU/CPU Worker).

    Compatible with both ``serve run cosyvoice_api:app`` and ``serve deploy serve_config.yaml``.
    """
    resolved = settings or Settings()
    worker_deployment = create_worker_deployment(resolved)
    ingress_deployment = create_ingress_deployment(resolved)
    return ingress_deployment.bind(worker_deployment.bind())


def build_app_from_args(args: dict[str, Any] | None = None) -> Any:
    """Ray Serve ``import_path`` application builder supporting ``serve_config.yaml`` args."""
    if not args:
        return build_app()
    settings = Settings.model_validate(args)
    return build_app(settings)


def __getattr__(name: str) -> Any:
    if name == "app":
        return build_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
