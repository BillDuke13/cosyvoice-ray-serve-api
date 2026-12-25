"""CLI entrypoint for CosyVoice 3.0 Ray Serve API (`cosyvoice-serve`)."""

from __future__ import annotations

import argparse
import os
import signal
from collections.abc import Sequence
from types import FrameType

import structlog

from cosyvoice_api.config import Settings
from cosyvoice_api.observability import configure_logging


def _configure_cuda_env_before_torch() -> None:
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _install_signal_handlers() -> None:
    def _handle_stop(signum: int, _frame: FrameType | None) -> None:
        # Restore default handler so a second SIGTERM doesn't interrupt graceful shutdown cleanup.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, _handle_stop)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cosyvoice-serve",
        description="Run the CosyVoice 3.0 Ray Serve API or standalone ASGI server.",
    )
    parser.add_argument("--host", default=None, help="Bind host (overrides SERVE_HOST).")
    parser.add_argument("--port", type=int, default=None, help="Bind port (overrides SERVE_PORT).")
    parser.add_argument(
        "--standalone-asgi",
        action="store_true",
        help="Run FastAPI + Uvicorn directly in one process without Ray (for local debugging).",
    )
    return parser


def _run_standalone_asgi(settings: Settings, host: str, port: int) -> None:
    import uvicorn

    from cosyvoice_api.api.app import create_fastapi_app
    from cosyvoice_api.engine.cosyvoice3_engine import CosyVoice3Engine
    from cosyvoice_api.serve.client import LocalWorkerClient

    logger = structlog.get_logger(__name__)
    logger.info("starting_standalone_asgi", host=host, port=port)

    settings.ensure_runtime_dirs(include_models=True, include_voices=True)
    engine = CosyVoice3Engine(settings)
    engine.load()
    try:
        worker_client = LocalWorkerClient(engine)
        fastapi_app = create_fastapi_app(worker=worker_client, settings=settings)
        uvicorn.run(fastapi_app, host=host, port=port, log_config=None)
    finally:
        engine.close()


def _run_ray_serve(settings: Settings, host: str, port: int) -> None:
    import ray
    from ray import serve

    from cosyvoice_api.serve.application import build_app

    logger = structlog.get_logger(__name__)
    logger.info(
        "starting_ray_serve",
        host=host,
        port=port,
        model_id=settings.model.model_id,
        llm_variant=settings.model.llm_variant,
        worker_min_replicas=settings.worker.min_replicas,
        worker_max_replicas=settings.worker.max_replicas,
    )

    attached_to_existing = bool(os.environ.get("RAY_ADDRESS"))
    if not ray.is_initialized():
        if attached_to_existing:
            ray.init(address="auto")
        else:
            ray.init()

    try:
        serve.start(http_options={"host": host, "port": port})
        serve.run(build_app(settings), name="cosyvoice_serve_app", blocking=True)
    except KeyboardInterrupt:
        logger.info("shutdown_signal_received")
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        try:
            if attached_to_existing:
                serve.delete("cosyvoice_serve_app")
            else:
                serve.shutdown()  # type: ignore[no-untyped-call]
        finally:
            if ray.is_initialized():
                ray.shutdown()


def main(argv: Sequence[str] | None = None) -> None:
    _configure_cuda_env_before_torch()
    args = build_parser().parse_args(argv)
    settings = Settings()
    configure_logging(settings)
    _install_signal_handlers()

    host = args.host or settings.serve_host
    port = args.port or settings.serve_port

    if args.standalone_asgi:
        _run_standalone_asgi(settings, host, port)
    else:
        _run_ray_serve(settings, host, port)


if __name__ == "__main__":
    main()
