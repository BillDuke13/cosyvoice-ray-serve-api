# Deployment Guide (v1.0.0)

## Prerequisites

- **Python 3.14** (pinned in `.python-version` and managed automatically by `uv`).
- **[uv](https://docs.astral.sh/uv/)** (`>= 0.14.0`).
- **libsndfile** (`sudo apt-get install -y libsndfile1` on Ubuntu/Debian; `brew install libsndfile` on macOS). CLI `ffmpeg` and `sox` are not required.
- **NVIDIA GPU (optional)**: Linux pulls `torch >= 2.16.0` (`cu135`, Turing `sm_75` through Blackwell `sm_120`) and `onnxruntime-gpu >= 1.32.0`. Requires NVIDIA driver `>= 580`.
- **Disk Space**: ~10 GB under `pretrained_models/Fun-CosyVoice3-0.5B/`.

---

## Local Execution & CLI

All settings classes load `.env` from the current working directory automatically, with shell environment variables taking precedence.

```bash
uv sync

# 1. Local single-node Ray Serve cluster (default 0.0.0.0:8000)
uv run cosyvoice-serve

# 2. Override host/port (equivalent to `uv run python -m cosyvoice_api`)
uv run cosyvoice-serve --host 127.0.0.1 --port 8000

# 3. Deploy onto an existing Ray cluster
uv run serve run cosyvoice_api:app

# 4. Declarative multi-deployment config (Ray cluster / KubeRay)
uv run serve deploy serve_config.yaml

# 5. Single-process FastAPI + Uvicorn (no Ray, for local debugging)
uv run cosyvoice-serve --standalone-asgi --host 127.0.0.1 --port 8000
```

### CLI Options (`cosyvoice-serve`)

| Flag | Default | Purpose |
| --- | --- | --- |
| `--host` | `SERVE_HOST` (`0.0.0.0`) | HTTP/WebSocket bind host |
| `--port` | `SERVE_PORT` (`8000`) | HTTP/WebSocket bind port |
| `--standalone-asgi` | `false` | Run FastAPI + Uvicorn directly in one process without Ray |

When `RAY_ADDRESS` is set, `cosyvoice-serve` attaches to the existing cluster (`ray.init(address="auto")`) and deletes only `cosyvoice_serve_app` on shutdown rather than stopping the shared cluster.

---

## Docker (CUDA 13.5 + Python 3.14)

`Dockerfile` builds a multi-stage image on `nvidia/cuda:13.5.1-cudnn-runtime-ubuntu24.04` using `ghcr.io/astral-sh/uv:0.14.0` with prebuilt wheels and no source compilation.

```bash
docker build -t cosyvoice-ray-serve-api:v1 .

# Option A: Pre-create host bind mounts writable by container UID/GID 10001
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

# Option B: If bind mounts are root-owned, start with --user 0;
# entrypoint.sh chowns /app/{tmp,logs,data,pretrained_models} and drops privileges via gosu to 10001:10001.

# CPU-only container
docker run -d -p 8000:8000 -e WORKER_NUM_GPUS=0 --name cosyvoice cosyvoice-ray-serve-api:v1

# Declarative Serve config inside container
docker run -d --gpus all \
  -p 8000:8000 \
  -v /path/to/serve_config.yaml:/app/serve_config.yaml \
  -e SERVE_CONFIG_PATH=/app/serve_config.yaml \
  cosyvoice-ray-serve-api:v1
```

### Container Runtime Behavior (`scripts/entrypoint.sh`)

- **Resource Limits**: Automatically detects cgroup v2/v1 CPU and memory caps (`--cpus`, `--memory`, Kubernetes limits). Allocates 80% of effective memory to Ray and 25% of that to the Ray object store.
- **GPU Detection**: Respects `CUDA_VISIBLE_DEVICES` (`""`, `-1`, or `NoDevFiles` forces CPU mode); otherwise queries `nvidia-smi`.
- **Health Check**: Built-in Docker `HEALTHCHECK` probes `GET http://127.0.0.1:${SERVE_PORT}/v1/ready` every `30s` (`start-period=120s`, `timeout=15s`, `retries=3`).
- **Ray Dashboard Security**: Ray Dashboard (`8265`) includes an unauthenticated Job Submission API. `entrypoint.sh` binds `--dashboard-host=127.0.0.1` by default — do not expose `8265` on `0.0.0.0` or public networks. For local debugging only, bind to host loopback (`-e RAY_DASHBOARD_HOST=0.0.0.0 -p 127.0.0.1:8265:8265`).

---

## Declarative Deployment (`serve_config.yaml`), Scale-to-Zero & KubeRay

`serve_config.yaml` ships ready for `serve deploy serve_config.yaml` and KubeRay `RayService` manifests:

- **`import_path: cosyvoice_api:app`** (default): Configures deployments from `runtime_env.env_vars` and deployment blocks.
- **`import_path: cosyvoice_api:build_app_from_args`**: Optional builder that forwards `args:` overrides in `serve_config.yaml` as `settings_overrides` to both `CosyVoiceIngress` and `CosyVoiceWorker` replicas while letting each replica resolve its own local `root_dir`.
- **Offline `serve deploy` from CPU Head Nodes / CI**: When `RAY_ADDRESS` is set or `WORKER_NUM_GPUS` is explicitly configured, `build_worker_actor_options()` preserves `num_gpus` even when the submitting host has no local CUDA device.
- **Live Reconfiguration**: Updating `deployments[CosyVoiceWorker].user_config.speaker_cache_size` in `serve_config.yaml` resizes the worker LRU speaker cache in place without restarting replicas.

### GPU Scale-to-Zero

Because `CosyVoiceIngress` (CPU, zero ML imports) is decoupled from `CosyVoiceWorker` (GPU), GPU replicas can scale to zero during idle periods while `/v1/health`, `/v1/ready`, `/v1/models`, `/v1/config`, `/v1/voices`, and `/docs` stay live without waking GPU workers:

```bash
WORKER_MIN_REPLICAS=0 \
WORKER_INITIAL_REPLICAS=0 \
WORKER_MAX_REPLICAS=4 \
WORKER_DOWNSCALE_TO_ZERO_DELAY_S=600 \
uv run cosyvoice-serve
```

In `serve_config.yaml` (or KubeRay `RayService`), set `min_replicas: 0`, `initial_replicas: 0`, and `downscale_to_zero_delay_s: 600` under `CosyVoiceWorker.autoscaling_config`.

---

## Environment Variables

### Server, Security, Paths & Cluster

| Variable | Local Default | Docker Default | Purpose |
| --- | --- | --- | --- |
| `COSYVOICE_ROOT_DIR` | repo root / CWD | `/app` | Base directory for `assets/voices`, `data/voices`, `pretrained_models`, and `logs` |
| `SERVE_HOST` | `0.0.0.0` | `0.0.0.0` | HTTP/WebSocket bind address |
| `SERVE_PORT` | `8000` | `8000` | HTTP/WebSocket bind port |
| `COSYVOICE_API_KEYS` | `""` (disabled) | `""` | Comma-separated Bearer API keys |
| `CORS_ALLOW_ORIGINS` | `*` | `*` | Comma-separated allowed CORS/WS origins (empty disables HTTP CORS and enforces WS same-origin against `Host`) |
| `LOG_LEVEL` | `INFO` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `LOG_FORMAT` | `console` | `json` | `console` (human-readable) or `json` (structured) |
| `COSYVOICE_MODELS_DIR` | `<root>/pretrained_models` | `/app/pretrained_models` | Directory storing downloaded model weights |
| `COSYVOICE_VOICES_DATA_DIR` | `<root>/data/voices` | `/app/data/voices` | Persistent directory for custom registered voices |
| `RAY_ADDRESS` | unset | `127.0.0.1:6379` (set by entrypoint) | Existing Ray cluster address (`cosyvoice-serve` attaches; offline `serve deploy` preserves `WORKER_NUM_GPUS`) |
| `RAY_DASHBOARD_HOST` | `127.0.0.1` | `127.0.0.1` | Ray Dashboard bind address inside container |
| `SERVE_CONFIG_PATH` | unset | unset | Optional path passed to `serve deploy` in `entrypoint.sh` |

### Model & Inference (`COSYVOICE_*`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `COSYVOICE_MODEL_ID` | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | HuggingFace / ModelScope model repository ID |
| `COSYVOICE_MODEL_DIR_NAME` | `Fun-CosyVoice3-0.5B` | Subdirectory under `COSYVOICE_MODELS_DIR` |
| `COSYVOICE_MODEL_SOURCE` | `auto` | `auto` (HuggingFace -> ModelScope fallback), `huggingface`, or `modelscope` |
| `COSYVOICE_HF_REVISION` | `main` | HuggingFace Hub branch, tag, or commit |
| `COSYVOICE_MODELSCOPE_REVISION` | `master` | ModelScope branch, tag, or commit |
| `COSYVOICE_LLM_VARIANT` | `rl` | `rl` (`llm.rl.pt`, recommended) or `base` (`llm.pt`) |
| `COSYVOICE_PRECISION` | `auto` | `auto` (`bf16` on Ampere+, `fp16` on Turing, `fp32` on CPU), `bf16`, `fp16`, or `fp32` |
| `COSYVOICE_COMPILE_MODE` | `none` | Optional dynamic `torch.compile` mode for DiT (`none`, `default`) |
| `COSYVOICE_DEFAULT_VOICE` | `qwen` | Default voice ID when omitted |
| `COSYVOICE_SPEAKER_CACHE_SIZE` | `64` | LRU capacity of precomputed speaker conditionings per worker (`1`–`2048`) |

### Audio (`AUDIO_*`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `AUDIO_SAMPLE_RATE` | `24000` | Synthesis output sample rate (Hz; Opus resamples to 48,000 Hz) |
| `AUDIO_REFERENCE_SAMPLE_RATE` | `16000` | Reference audio feature-extraction sample rate (Hz) |
| `AUDIO_MAX_REFERENCE_AUDIO_BYTES` | `26214400` (25 MiB) | Max uploaded / base64 reference audio bytes (`413` if exceeded; also derives HTTP request body cap) |
| `AUDIO_MAX_REFERENCE_DURATION_S` | `30.0` | Hard duration cap on decoded reference clips in seconds (`> 0.0` to `30.0`; min clip `0.1s`) |
| `AUDIO_MAX_CUSTOM_VOICES` | `256` | Maximum number of persistent custom voices under `data/voices/` (`1`–`10000`) |
| `AUDIO_MP3_BITRATE` | `192000` | LAME MP3 bitrate in bps (`32000`–`320000`) |
| `AUDIO_OPUS_BITRATE` | `64000` | Ogg/Opus bitrate in bps (`16000`–`256000`; encoded at 48 kHz) |
| `AUDIO_AAC_BITRATE` | `128000` | AAC ADTS bitrate in bps (`32000`–`320000`) |

### Ray Serve Ingress (`INGRESS_*`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `INGRESS_MIN_REPLICAS` / `INGRESS_MAX_REPLICAS` | `1` / `4` | CPU Ingress replica range (`min >= 1`) |
| `INGRESS_INITIAL_REPLICAS` | `min_replicas` | Optional initial Ingress replicas (`min <= initial <= max`) |
| `INGRESS_TARGET_ONGOING_REQUESTS` | `32` | Autoscaling target concurrency per Ingress replica |
| `INGRESS_MAX_ONGOING_REQUESTS` | `64` | Hard concurrency limit per Ingress replica |
| `INGRESS_MAX_QUEUED_REQUESTS` | `128` | Max queued requests across Ingress (`-1` disables cap) |
| `INGRESS_NUM_CPUS` | `1.0` | CPU allocation per Ingress replica (`num_gpus` is always `0`) |
| `INGRESS_HEALTH_CHECK_PERIOD_S` / `INGRESS_HEALTH_CHECK_TIMEOUT_S` | `15.0` / `30.0` | Ray Serve Ingress replica health check cadence and timeout |
| `INGRESS_GRACEFUL_SHUTDOWN_TIMEOUT_S` | `30.0` | Graceful shutdown drain window for Ingress replicas |

### Ray Serve Worker (`WORKER_*`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `WORKER_MIN_REPLICAS` / `WORKER_MAX_REPLICAS` | `1` / `2` (`4` Docker) | GPU/CPU Worker replica range (`0` enables scale-to-zero) |
| `WORKER_INITIAL_REPLICAS` | `min_replicas` | Optional initial Worker replicas (`min <= initial <= max`) |
| `WORKER_NUM_GPUS` / `WORKER_NUM_CPUS` | `1.0` / `2.0` | Per-Worker resources (`WORKER_NUM_GPUS=0` forces CPU) |
| `WORKER_TARGET_ONGOING_REQUESTS` | `2` | Autoscaling target concurrency per Worker |
| `WORKER_MAX_ONGOING_REQUESTS` | `4` | Hard concurrency limit per Worker |
| `WORKER_MAX_QUEUED_REQUESTS` | `20` | Max queued requests across Worker deployment (`-1` disables cap) |
| `WORKER_UPSCALE_DELAY_S` / `WORKER_DOWNSCALE_DELAY_S` | `10.0` / `300.0` | Scale-up and scale-down (`N -> N-1`) stabilization delays |
| `WORKER_DOWNSCALE_TO_ZERO_DELAY_S` | unset | Optional idle delay for `1 -> 0` transition (applied when `WORKER_MIN_REPLICAS=0`) |
| `WORKER_LOOK_BACK_PERIOD_S` | `30.0` | Autoscaling metrics averaging window |
| `WORKER_HEALTH_CHECK_PERIOD_S` / `WORKER_HEALTH_CHECK_TIMEOUT_S` | `15.0` / `30.0` | Ray Serve Worker replica health check cadence and timeout |
| `WORKER_GRACEFUL_SHUTDOWN_TIMEOUT_S` / `WORKER_GRACEFUL_SHUTDOWN_WAIT_LOOP_S` | `60.0` / `5.0` | Graceful shutdown drain window and wait loop interval |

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
