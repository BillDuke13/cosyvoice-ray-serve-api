# Deployment Guide (v1.0.0)

## Prerequisites

- **Python 3.14** (managed automatically via `.python-version` and `uv`).
- **[uv](https://docs.astral.sh/uv/)** (`>= 0.14.0`).
- **libsndfile** (`sudo apt-get install -y libsndfile1` on Ubuntu/Debian; `brew install libsndfile` on macOS). CLI `ffmpeg` and `sox` are no longer needed.
- **NVIDIA GPU (optional)**: Linux pulls `torch >= 2.16.0` (`cu135`, Turing `sm_75` through Blackwell `sm_120`) and `onnxruntime-gpu >= 1.32.0`. Requires NVIDIA driver `>= 580`.
- **Disk Space**: ~10 GB under `pretrained_models/Fun-CosyVoice3-0.5B/`.

---

## Local Execution

```bash
uv sync

# 1. Local single-node Ray Serve cluster (default port 8000)
uv run cosyvoice-serve

# 2. Deploy to an existing Ray cluster
uv run serve run cosyvoice_api:app

# 3. Declarative multi-deployment config (production / KubeRay)
uv run serve deploy serve_config.yaml

# 4. Single-process FastAPI + Uvicorn (no Ray, great for local debugging)
uv run cosyvoice-serve --standalone-asgi --port 8000
```

---

## Docker (CUDA 13.5 + Python 3.14)

`Dockerfile` builds a lean multi-stage image on `nvidia/cuda:13.5.1-cudnn-runtime-ubuntu24.04` using `ghcr.io/astral-sh/uv:0.14.0` with zero source compilation.

```bash
docker build -t cosyvoice-ray-serve-api:v1 .

# Ensure host bind-mount directories are writable by container UID/GID 10001
mkdir -p /path/to/pretrained_models /path/to/voices
chown -R 10001:10001 /path/to/pretrained_models /path/to/voices

# GPU (API listens on port 8000; Ray Dashboard stays on 127.0.0.1:8265 inside container)
docker run -d --gpus all \
  -p 8000:8000 \
  -v /path/to/pretrained_models:/app/pretrained_models \
  -v /path/to/voices:/app/data/voices \
  -e COSYVOICE_API_KEYS="sk-my-secret-key" \
  --name cosyvoice \
  cosyvoice-ray-serve-api:v1

# Declarative Serve config inside container
docker run -d --gpus all \
  -p 8000:8000 \
  -v /path/to/serve_config.yaml:/app/serve_config.yaml \
  -e SERVE_CONFIG_PATH=/app/serve_config.yaml \
  cosyvoice-ray-serve-api:v1
```

> **Security warning**: Ray Dashboard (`8265`) ships with an unauthenticated Job Submission API. `entrypoint.sh` binds `--dashboard-host=127.0.0.1` by default — do **not** expose `8265` on `0.0.0.0` or public networks. If needed for local debugging, override `-e RAY_DASHBOARD_HOST=0.0.0.0 -p 127.0.0.1:8265:8265` on a trusted loopback interface only.

Health check: `GET /v1/ready` (`200` when Worker is ready or `scaled_to_zero`, `503` if unhealthy).

---

## Scale-to-Zero & KubeRay

Because `CosyVoiceIngress` (CPU) is decoupled from `CosyVoiceWorker` (GPU), you can scale GPU replicas to zero during idle periods while keeping `/v1/health`, `/v1/ready`, `/v1/models`, `/v1/config`, `/v1/voices`, and `/docs` live without waking GPU workers:

```bash
WORKER_MIN_REPLICAS=0 \
WORKER_INITIAL_REPLICAS=0 \
WORKER_MAX_REPLICAS=4 \
WORKER_DOWNSCALE_TO_ZERO_DELAY_S=600 \
uv run cosyvoice-serve
```

In `serve_config.yaml` (and KubeRay `RayService` manifests), set `min_replicas: 0`, `initial_replicas: 0`, and `downscale_to_zero_delay_s: 600` under `CosyVoiceWorker.autoscaling_config`.

---

## Environment Variables

### Server, Security & Observability

| Variable | Local Default | Docker Default | Purpose |
| --- | --- | --- | --- |
| `SERVE_HOST` | `0.0.0.0` | `0.0.0.0` | HTTP/WS bind address |
| `SERVE_PORT` | `8000` | `8000` | HTTP/WS bind port |
| `COSYVOICE_API_KEYS` | `""` (disabled) | `""` | Comma-separated Bearer API keys |
| `CORS_ALLOW_ORIGINS` | `*` | `*` | Comma-separated allowed CORS/WS origins (empty disables CORS) |
| `RAY_DASHBOARD_HOST` | `127.0.0.1` | `127.0.0.1` | Ray Dashboard bind address inside container |
| `LOG_LEVEL` | `INFO` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `LOG_FORMAT` | `console` | `json` | `console` (human-readable) or `json` (structured) |
| `COSYVOICE_MODELS_DIR` | `<root>/pretrained_models` | `/app/pretrained_models` | Directory storing downloaded model weights |
| `COSYVOICE_VOICES_DATA_DIR` | `<root>/data/voices` | `/app/data/voices` | Persistent directory for custom registered voices |
| `SERVE_CONFIG_PATH` | unset | unset | Optional path passed to `serve deploy` in `entrypoint.sh` |

### Model & Inference (`COSYVOICE_*`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `COSYVOICE_MODEL_ID` | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | HuggingFace / ModelScope model repository ID |
| `COSYVOICE_MODEL_DIR_NAME` | `Fun-CosyVoice3-0.5B` | Subdirectory under `COSYVOICE_MODELS_DIR` |
| `COSYVOICE_MODEL_SOURCE` | `auto` | `auto` (HuggingFace -> ModelScope fallback), `huggingface`, or `modelscope` |
| `COSYVOICE_HF_REVISION` | `main` | HuggingFace Hub branch/tag/commit |
| `COSYVOICE_MODELSCOPE_REVISION` | `master` | ModelScope branch/tag/commit |
| `COSYVOICE_LLM_VARIANT` | `rl` | `rl` (`llm.rl.pt`, recommended) or `base` (`llm.pt`) |
| `COSYVOICE_PRECISION` | `auto` | `auto` (`bf16` on Ampere+, `fp16` on Turing, `fp32` on CPU), `bf16`, `fp16`, or `fp32` |
| `COSYVOICE_COMPILE_MODE` | `none` | Optional dynamic `torch.compile` mode for DiT (`none`, `default`) |
| `COSYVOICE_DEFAULT_VOICE` | `qwen` | Default voice ID when omitted |
| `COSYVOICE_SPEAKER_CACHE_SIZE` | `64` | LRU capacity of precomputed speaker conditionings per worker |

### Audio (`AUDIO_*`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `AUDIO_MAX_REFERENCE_AUDIO_BYTES` | `26214400` (25 MiB) | Max uploaded / base64 reference audio bytes (`413` if exceeded) |
| `AUDIO_MAX_REFERENCE_DURATION_S` | `30.0` | Hard duration cap on decoded reference clips (seconds; min `0.1s`) |
| `AUDIO_MAX_CUSTOM_VOICES` | `256` | Maximum number of persistent custom voices under `data/voices/` |
| `AUDIO_MP3_BITRATE` | `192000` | LAME MP3 bitrate (bps) |
| `AUDIO_OPUS_BITRATE` | `64000` | Ogg/Opus bitrate (bps; encoded at 48 kHz) |
| `AUDIO_AAC_BITRATE` | `128000` | AAC ADTS bitrate (bps) |

### Ray Serve Scaling (`INGRESS_*` / `WORKER_*`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `INGRESS_MIN_REPLICAS` / `INGRESS_MAX_REPLICAS` | `1` / `4` | CPU Ingress replica range |
| `INGRESS_INITIAL_REPLICAS` | `min_replicas` | Optional initial Ingress replicas (`min <= initial <= max`) |
| `INGRESS_MAX_ONGOING_REQUESTS` | `64` | Max concurrent HTTP/WS requests per Ingress replica |
| `WORKER_MIN_REPLICAS` / `WORKER_MAX_REPLICAS` | `1` / `2` (`4` Docker) | GPU/CPU Worker replica range (`0` enables scale-to-zero) |
| `WORKER_INITIAL_REPLICAS` | `min_replicas` | Optional initial Worker replicas (`min <= initial <= max`) |
| `WORKER_NUM_GPUS` / `WORKER_NUM_CPUS` | `1.0` / `2.0` | Per-Worker resources (`WORKER_NUM_GPUS=0` forces CPU) |
| `WORKER_TARGET_ONGOING_REQUESTS` | `2` | Autoscaling target concurrency per Worker |
| `WORKER_MAX_ONGOING_REQUESTS` | `4` | Hard concurrency limit per Worker |
| `WORKER_MAX_QUEUED_REQUESTS` | `20` | Max queued requests across Worker deployment |
| `WORKER_DOWNSCALE_DELAY_S` | `300.0` | Idle delay before scaling down (`N -> N-1`) |
| `WORKER_DOWNSCALE_TO_ZERO_DELAY_S` | unset | Optional idle delay for `1 -> 0` transition |

---

## Migrating from v0.3 to v1.0

| v0.3 (Removed) | v1.0 Replacement |
| --- | --- |
| `POST /tts` | `POST /v1/audio/speech` |
| `POST /zero_shot_tts` | `POST /v1/tts/zero-shot` (or `/v1/audio/speech` with `ref_audio` + `ref_text`) |
| `POST /cross_lingual_tts` | `POST /v1/tts/cross-lingual` (or `/v1/audio/speech` with `ref_audio`) |
| `POST /instruct_tts` | `POST /v1/tts/instruct` (or `/v1/audio/speech` with `instructions`) |
| `GET /health` / `GET /v1/model/cosyvoice/healthcheck` | `GET /v1/health` (liveness) and `GET /v1/ready` (readiness) |
| `GET /config` | `GET /v1/config` |
| `MIN_REPLICAS` / `MAX_REPLICAS` / `NUM_GPUS_PER_REPLICA` | `WORKER_MIN_REPLICAS` / `WORKER_MAX_REPLICAS` / `WORKER_NUM_GPUS` |
| `COSYVOICE_MODEL_REVISION` | `COSYVOICE_HF_REVISION` / `COSYVOICE_MODELSCOPE_REVISION` + `COSYVOICE_MODEL_SOURCE` |
| `MAX_REFERENCE_AUDIO_BYTES` | `AUDIO_MAX_REFERENCE_AUDIO_BYTES` |
