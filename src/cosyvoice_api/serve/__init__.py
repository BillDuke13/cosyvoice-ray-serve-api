"""Ray Serve decoupled Ingress + Worker deployments and clients."""

from typing import Any

from cosyvoice_api.serve.client import LocalWorkerClient, RayWorkerClient, WorkerClient

__all__ = [
    "CosyVoiceIngressImpl",
    "CosyVoiceWorkerImpl",
    "LocalWorkerClient",
    "RayWorkerClient",
    "WorkerClient",
    "app",
    "build_app",
    "build_app_from_args",
    "build_worker_actor_options",
    "create_ingress_deployment",
    "create_worker_deployment",
]


def __getattr__(name: str) -> Any:
    if name in {"app", "build_app", "build_app_from_args"}:
        from cosyvoice_api.serve import application

        return getattr(application, name)
    if name in {"CosyVoiceIngressImpl", "create_ingress_deployment"}:
        from cosyvoice_api.serve import ingress

        return getattr(ingress, name)
    if name in {"CosyVoiceWorkerImpl", "build_worker_actor_options", "create_worker_deployment"}:
        from cosyvoice_api.serve import worker

        return getattr(worker, name)
    raise AttributeError(f"module 'cosyvoice_api.serve' has no attribute {name!r}")
