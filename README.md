# CosyVoice 3.0 Ray Serve API

A **Ray Serve 2.61 + FastAPI** text-to-speech service for [**CosyVoice 3.0**](https://github.com/QwenAudio/CosyVoice) (`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`).

Built for **Python 3.14**, **PyTorch 2.16 (CUDA 13.5)**, **Transformers 5.27+**, and **PyAV 19**. It provides a first-party pure-inference CosyVoice 3.0 runtime (defaulting to the RL post-trained `llm.rl.pt` checkpoint), decoupled CPU Ingress and GPU/CPU Worker deployments, an OpenAI-compatible `/v1/audio/speech` API, multi-format in-memory streaming (`mp3`, `wav`, `pcm`, `opus`, `flac`, `aac`), custom voice management, and bidirectional WebSocket streaming (`WS /v1/audio/speech/stream`).

## Highlights (v1.0.0)

- **Latest CosyVoice 3.0 Weights & Dual-Hub Download**: Defaults to `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` **`llm.rl.pt`** (RL post-trained: Chinese CER `0.81%`, English WER `1.68%`), switchable to `base` (`llm.pt`), with automatic **HuggingFace Hub -> ModelScope** fallback and `FileLock` download safety.
- **First-Party Pure-Inference Core**: Replaces vendored `cosyvoice/` and drops `matcha-tts`, `transformers==4.51.3` pinning (fixes upstream `#1953` KV-cache attention-mask width bug on `transformers >= 4.53 / 5.x`), `torchaudio`, `torchcodec`, `openai-whisper`, `diffusers`, `x-transformers`, and training code. Verified 100% state-dict parity (`llm.rl.pt` 293/293, `flow.pt` 330/330, `hift.pt` 328/328).
- **Lower Latency & Modern Precision**: Uses event-driven `threading.Condition` streaming (no `time.sleep(0.1)` polling), vectorized GPU RAS sampling, config-only `Qwen2Config` initialization with direct `Qwen2Model` forward (skips unused 151k-vocab text `lm_head`), FP32 rotary preservation under native **BF16** (Ampere+/Hopper/Blackwell) and **FP16** (Turing), optional `torch.compile`, and an LRU speaker conditioning cache.
- **CosyVoice 3.0 Control & Phoneme Preservation**: Preserves `<|endofprompt|>` markers and bracketed pronunciation/control tags (such as `[AY1]`, `[h][ào]`, and `[laughter]`) across Chinese and English text normalization.
- **In-Memory Multi-Format Audio Pipeline**: Streams `mp3`, `wav`, `pcm`, `opus` (48 kHz Ogg), `flac`, and `aac` through a thread-safe `PyAV` encoder with zero temporary files and no external `ffmpeg` or `sox` binaries.
- **Decoupled Zero-ML CPU Ingress + GPU/CPU Worker**: `CosyVoiceIngress` uses Ray Serve 2.61 late-bound `@serve.ingress()` and imports zero ML libraries (`torch`, `transformers`, `onnxruntime`). `CosyVoiceWorker` scales independently and supports **scale-to-zero** (`WORKER_MIN_REPLICAS=0`) plus live `speaker_cache_size` reconfiguration.
- **Hardened HTTP & WebSocket Runtime**: Enforces `413` body limits on both `Content-Length` and chunked uploads, cleans up worker locks and GPU streams immediately on mid-stream HTTP disconnect, delivers bi-streaming EOF under full-queue backpressure, and validates Bearer API keys and WebSocket `Origin` headers.

## Requirements

- **Python 3.14** (pinned in `.python-version`, managed automatically by `uv`)
- **[uv](https://docs.astral.sh/uv/)** (`>= 0.14.0`)
- **libsndfile** (`libsndfile1` on Ubuntu/Debian; `libsndfile` via Homebrew on macOS). External `ffmpeg` and `sox` binaries are not required.
- **NVIDIA GPU (optional, recommended)**: Linux installs `torch >= 2.16.0` from PyTorch's CUDA 13.5 (`cu135`) index (Turing `sm_75` through Blackwell `sm_120`, NVIDIA driver `>= 580`) and `onnxruntime-gpu >= 1.32.0`. CPU fallback activates automatically when CUDA is unavailable.

## Quick Start

### Local

1. Install Python 3.14 and locked dependencies:

   ```bash
   uv sync
   ```

2. Start the service (all settings also load from `.env` if present):

   ```bash
   # Single-node local Ray Serve cluster (binds SERVE_HOST:SERVE_PORT, default 0.0.0.0:8000)
   uv run cosyvoice-serve

   # Custom host/port (equivalent to `uv run python -m cosyvoice_api`)
   uv run cosyvoice-serve --host 127.0.0.1 --port 8000

   # Deploy onto an existing Ray cluster
   uv run serve run cosyvoice_api:app

   # Declarative production deployment (Ray cluster / KubeRay)
   uv run serve deploy serve_config.yaml

   # Single-process FastAPI + Uvicorn (no Ray, for local debugging)
   uv run cosyvoice-serve --standalone-asgi --host 127.0.0.1 --port 8000
   ```

   On first startup, `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` downloads automatically (HuggingFace Hub with ModelScope fallback) into `pretrained_models/Fun-CosyVoice3-0.5B/`.

3. Call with the **OpenAI Python SDK**:

   ```python
   from openai import OpenAI

   client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-required")

   with client.audio.speech.with_streaming_response.create(
       model="cosyvoice3",
       voice="qwen",
       input="你好，欢迎体验基于 Ray Serve 的 CosyVoice 3.0 语音合成服务。",
       response_format="mp3",
       instructions="请用温暖自然的语气朗读。",
   ) as response:
       response.stream_to_file("hello.mp3")
   ```

4. Or call with `curl`:

   ```bash
   curl -X POST http://localhost:8000/v1/audio/speech \
     -H "Content-Type: application/json" \
     -d '{"model":"cosyvoice3","input":"Hello from CosyVoice 3.0!","voice":"qwen","response_format":"mp3"}' \
     --output hello.mp3
   ```

### Docker

```bash
docker build -t cosyvoice-ray-serve-api:v1 .

# Pre-create bind mounts writable by container UID/GID 10001
mkdir -p /path/to/pretrained_models /path/to/voices
chown -R 10001:10001 /path/to/pretrained_models /path/to/voices

# GPU (requires NVIDIA Container Toolkit)
docker run -d --gpus all \
  -p 8000:8000 \
  -v /path/to/pretrained_models:/app/pretrained_models \
  -v /path/to/voices:/app/data/voices \
  --name cosyvoice \
  cosyvoice-ray-serve-api:v1

# CPU-only container
docker run -d -p 8000:8000 -e WORKER_NUM_GPUS=0 --name cosyvoice cosyvoice-ray-serve-api:v1

# Declarative Serve config inside container
docker run -d --gpus all \
  -p 8000:8000 \
  -v /path/to/serve_config.yaml:/app/serve_config.yaml \
  -e SERVE_CONFIG_PATH=/app/serve_config.yaml \
  cosyvoice-ray-serve-api:v1
```

> **Security note**: The Ray Dashboard binds to `127.0.0.1:8265` inside the container and is not exposed publicly. Do not publish port `8265` on a public interface without authentication.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/v1/audio/speech` | OpenAI-compatible TTS (`mp3`/`wav`/`pcm`/`opus`/`flac`/`aac`; buffered, raw stream, or SSE; supports `instructions`, `ref_audio`, `ref_text`, `seed`) |
| `GET` | `/v1/models` | OpenAI-compatible model catalog |
| `POST` | `/v1/tts/zero-shot` | Zero-shot voice cloning (`multipart/form-data`: audio + transcript) |
| `POST` | `/v1/tts/cross-lingual` | Cross-lingual voice cloning (`multipart/form-data`: audio only) |
| `POST` | `/v1/tts/instruct` | Style, dialect, or emotion synthesis over a registered voice (`application/json`) |
| `POST` | `/v1/tts/voice-conversion` | Speech-to-speech voice conversion (`multipart/form-data`) |
| `GET` | `/v1/voices` | List built-in and custom registered voices |
| `POST` | `/v1/voices` | Register or update a persistent custom voice clip (`201 Created`) |
| `DELETE` | `/v1/voices/{voice_id}` | Delete a custom voice and evict worker cache (built-in voices return `403`) |
| `WS` | `/v1/audio/speech/stream` | Bidirectional real-time streaming (text deltas in -> binary or base64 audio out) |
| `GET` | `/v1/health` | Ingress liveness probe (`200`) |
| `GET` | `/v1/ready` | Worker readiness probe (`200` for `ready`/`scaled_to_zero`, `503` for `unhealthy`) |
| `GET` | `/v1/config` | Active model, precision, cache counters, and deployment topology |
| `GET` | `/metrics` | Prometheus exposition metrics (requests, duration, TTFB, RTF, audio duration, active streams) |

Interactive OpenAPI 3.1 docs are served at `GET /docs`.

## Project Layout

```text
.
├── src/cosyvoice_api/
│   ├── api/                # FastAPI app, ASGI limits/tracing middleware, auth, routes, streaming
│   ├── audio/              # PyAV + soxr in-memory decoder and thread-safe streaming encoder
│   ├── engine/             # TTSEngine protocol, dual-hub FileLock downloader, LRU speaker cache
│   ├── models/cosyvoice3/  # First-party pure-inference Qwen2 LM, DiT Flow, HiFT, ONNX & text frontend
│   ├── serve/              # Ray Serve CosyVoiceIngress, CosyVoiceWorker, clients, app builders
│   ├── voices/             # Built-in + persistent custom VoiceStore
│   ├── cli.py              # cosyvoice-serve / python -m cosyvoice_api entrypoint
│   ├── config.py           # Typed pydantic-settings configuration
│   └── observability.py    # structlog + Prometheus metrics
├── assets/voices/          # Built-in reference clips (default: qwen.wav)
├── docs/                   # API reference, architecture overview, deployment guide
├── scripts/entrypoint.sh   # Container Ray head + cgroup resource detection + graceful shutdown
├── serve_config.yaml       # Declarative Ray Serve 2.61 / KubeRay configuration
├── Dockerfile              # Multi-stage CUDA 13.5 + Python 3.14 image
└── tests/                  # Unit, parity, API, WebSocket, and Ray Serve composition tests
```

## Development

```bash
bash -n scripts/entrypoint.sh
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests
uv lock --check
uv run pytest -v
```

## Documentation

- [API Reference](docs/api.md) — OpenAI compatibility, native `/v1/tts/*`, `/v1/voices`, WebSocket protocol, limits, headers, and error envelopes
- [Architecture](docs/architecture.md) — Decoupled Ray Serve Ingress/Worker design, first-party CosyVoice 3.0 core, streaming lifecycle, and PyAV audio pipeline
- [Deployment Guide](docs/deployment.md) — Environment variables, CLI options, Docker/CUDA 13.5, `serve_config.yaml`, KubeRay scale-to-zero, and v0.3 -> v1.0 migration

## License

Apache 2.0. See [LICENSE](LICENSE). Model weights are subject to their respective upstream licenses.
