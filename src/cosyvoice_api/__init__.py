"""CosyVoice 3.0 Ray Serve API package."""

from typing import Any

from cosyvoice_api.config import (
    AudioSettings,
    IngressSettings,
    ModelSettings,
    Settings,
    WorkerSettings,
)
from cosyvoice_api.observability import configure_logging

__version__ = "1.0.0"

__all__ = [
    "AudioSettings",
    "IngressSettings",
    "ModelSettings",
    "Settings",
    "WorkerSettings",
    "__version__",
    "app",
    "build_app",
    "build_app_from_args",
    "configure_logging",
    "create_fastapi_app",
]


def __getattr__(name: str) -> Any:
    if name in {"app", "build_app", "build_app_from_args"}:
        from cosyvoice_api.serve import application

        return getattr(application, name)
    if name == "create_fastapi_app":
        from cosyvoice_api.api.app import create_fastapi_app

        return create_fastapi_app
    raise AttributeError(f"module 'cosyvoice_api' has no attribute {name!r}")
