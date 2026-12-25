# syntax=docker/dockerfile:1.7
# Multi-stage image for CosyVoice 3.0 Ray Serve API (v1.0.0).
# Uses CUDA 13.5 (Turing sm_75 through Blackwell sm_120) and uv-managed Python 3.14.
# All Python 3.14 dependencies install from prebuilt wheels (no build-essential or CLI ffmpeg/sox).

ARG CUDA_IMAGE=nvidia/cuda:13.5.1-cudnn-runtime-ubuntu24.04

# ---------- builder: install locked Python 3.14 dependencies and package ----------
FROM ${CUDA_IMAGE} AS builder

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

ENV DEBIAN_FRONTEND=noninteractive \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON=3.14 \
    UV_PYTHON_INSTALL_DIR=/python \
    UV_PROJECT_ENVIRONMENT=/app/.venv

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Layer 1: sync third-party dependencies only so edits to src/ stay cached.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=.python-version,target=.python-version \
    uv sync --locked --no-dev --no-install-project

# Layer 2: install the first-party cosyvoice_api package into /app/.venv.
COPY pyproject.toml uv.lock .python-version README.md ./
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

# ---------- runtime ----------
FROM ${CUDA_IMAGE}

ARG APP_UID=10001
ARG APP_GID=10001

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONFAULTHANDLER=1 \
    PYTHONHASHSEED=random \
    TZ=UTC \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    HOME=/home/cosyvoice \
    XDG_CACHE_HOME=/app/tmp/cache \
    HF_HOME=/app/tmp/cache/huggingface \
    MODELSCOPE_CACHE=/app/tmp/cache/modelscope

# CUDA 13.x minor-version compatibility accepts host drivers >= 580.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    NVIDIA_REQUIRE_CUDA="cuda>=13.0"

# Target architectures from Turing (7.5) through Blackwell (12.0).
ENV CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CUDA_LAUNCH_BLOCKING=0 \
    CUDA_CACHE_PATH=/tmp/cuda_cache \
    TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;12.0" \
    TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 \
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

ENV RAY_DISABLE_DOCKER_CPU_WARNING=1 \
    RAY_DEDUP_LOGS=0 \
    RAY_memory_monitor_refresh_ms=5000 \
    RAY_memory_usage_threshold=0.90 \
    RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE=1 \
    RAY_enable_gpu_detection=1 \
    RAY_DASHBOARD_HOST=127.0.0.1

# Application defaults (names match src/cosyvoice_api/config.py and serve_config.yaml).
ENV COSYVOICE_ROOT_DIR=/app \
    SERVE_HOST=0.0.0.0 \
    SERVE_PORT=8000 \
    LOG_FORMAT=json \
    LOG_LEVEL=INFO \
    COSYVOICE_MODEL_ID=FunAudioLLM/Fun-CosyVoice3-0.5B-2512 \
    COSYVOICE_MODEL_DIR_NAME=Fun-CosyVoice3-0.5B \
    COSYVOICE_MODEL_SOURCE=auto \
    COSYVOICE_LLM_VARIANT=rl \
    COSYVOICE_PRECISION=auto \
    WORKER_MIN_REPLICAS=1 \
    WORKER_MAX_REPLICAS=4 \
    WORKER_MAX_ONGOING_REQUESTS=4 \
    WORKER_MAX_QUEUED_REQUESTS=20 \
    INGRESS_MIN_REPLICAS=1 \
    INGRESS_MAX_REPLICAS=4

ENV PATH="/app/.venv/bin:$PATH"

# PyAV wheels bundle libavcodec/libavformat/libswresample; only libsndfile1 is required on the OS.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    curl \
    ca-certificates \
    procps \
    gosu \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

# Allocate a deterministic non-root UID/GID (Ubuntu 24.04 already occupies UID 1000 for `ubuntu`).
RUN groupadd --gid ${APP_GID} cosyvoice \
    && useradd --uid ${APP_UID} --gid ${APP_GID} --create-home --home-dir /home/cosyvoice --shell /usr/sbin/nologin cosyvoice

WORKDIR /app

# Both /python and /app/.venv are required because the venv symlinks the managed interpreter.
COPY --from=builder /python /python
COPY --from=builder /app/.venv /app/.venv

COPY --chown=${APP_UID}:${APP_GID} assets/ /app/assets/
COPY --chown=${APP_UID}:${APP_GID} scripts/entrypoint.sh /app/scripts/entrypoint.sh
COPY --chown=${APP_UID}:${APP_GID} serve_config.yaml /app/serve_config.yaml

RUN mkdir -p /app/tmp/cache /app/logs /app/data/voices /app/pretrained_models /tmp/cuda_cache /home/cosyvoice \
    && chown -R ${APP_UID}:${APP_GID} /app/tmp /app/logs /app/data /app/pretrained_models /tmp/cuda_cache /home/cosyvoice \
    && chmod +x /app/scripts/entrypoint.sh

# Only expose the API port by default; Ray Dashboard (8265) binds to 127.0.0.1 unless overridden.
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=15s --start-period=120s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${SERVE_PORT}/v1/ready || exit 1

USER ${APP_UID}:${APP_GID}

ENTRYPOINT ["/app/scripts/entrypoint.sh"]
