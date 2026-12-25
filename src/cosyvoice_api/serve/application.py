"""Ray Serve composed application graph binding CosyVoiceIngress -> CosyVoiceWorker."""

from __future__ import annotations

from typing import Any

from cosyvoice_api.config import Settings
from cosyvoice_api.serve.ingress import create_ingress_deployment
from cosyvoice_api.serve.worker import create_worker_deployment


def build_app(
    settings: Settings | None = None,
    *,
    settings_overrides: dict[str, Any] | None = None,
) -> Any:
    """Build the composed Ray Serve Application (CPU Ingress -> GPU/CPU Worker).

    Compatible with ``serve run cosyvoice_api:app``, ``serve deploy serve_config.yaml``,
    and ``cosyvoice_api:build_app_from_args`` with ``args:`` overrides.
    """
    resolved = settings or (
        Settings.model_validate(settings_overrides) if settings_overrides else Settings()
    )
    worker_deployment = create_worker_deployment(resolved)
    ingress_deployment = create_ingress_deployment(resolved)

    worker_kwargs: dict[str, Any] = {}
    ingress_kwargs: dict[str, Any] = {}
    if settings is not None:
        worker_kwargs["settings"] = settings
        ingress_kwargs["settings"] = settings
    elif settings_overrides:
        # Pass raw override dict so remote replicas resolve default local root_dir paths
        # while still honoring all explicit serve_config.yaml args overrides.
        worker_kwargs["settings_overrides"] = dict(settings_overrides)
        ingress_kwargs["settings_overrides"] = dict(settings_overrides)

    return ingress_deployment.bind(worker_deployment.bind(**worker_kwargs), **ingress_kwargs)


def build_app_from_args(args: dict[str, Any] | None = None) -> Any:
    """Ray Serve ``import_path`` application builder supporting ``serve_config.yaml`` args."""
    if not args:
        return build_app()
    return build_app(settings_overrides=dict(args))


def __getattr__(name: str) -> Any:
    if name == "app":
        return build_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
