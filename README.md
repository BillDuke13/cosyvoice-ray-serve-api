# CosyVoice 3.0 Ray Serve API

Production-grade **Ray Serve 2.61 + FastAPI** text-to-speech service for [**CosyVoice 3.0**](https://github.com/QwenAudio/CosyVoice) (`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`).

Built from the ground up for **Python 3.14**, **PyTorch 2.16 (CUDA 13.5)**, **Transformers 5.27+**, and **PyAV 19** — with a clean first-party pure-inference CosyVoice 3.0 runtime (defaulting to the official RL post-trained `llm.rl.pt` checkpoint), decoupled CPU Ingress + GPU Worker deployments, OpenAI-compatible `/v1/audio/speech`, multi-format gapless streaming (`mp3`, `wav`, `pcm`, `opus`, `flac`, `aac`), custom voice management, and true bidirectional WebSocket streaming (`WS /v1/audio/speech/stream`).

## Highlights (v1.0.0)

- **Latest CosyVoice 3.0 Weights & Dual-Hub Download**: Defaults to `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` **`llm.rl.pt`** (RL post-trained: Chinese CER `0.81%`, English WER `1.68%`), switchable to `base` (`llm.pt`), with automatic **HuggingFace Hub + ModelScope** fallback.
- **First-Party Pure-Inference Core**: Completely replaces vendored `cosyvoice/`, eliminating `matcha-tts`, `transformers==4.51.3` pinning (fixes upstream `#1953` KV-cache attention-mask bug on `transformers >= 4.53 / 5.x`), `torchaudio`, `torchcodec`, `openai-whisper`, `diffusers`, `x-transformers`, and training dead code.
- **Lower Latency & Higher Efficiency**: Event-driven `threading.Condition` streaming (removes upstream `time.sleep(0.1)` polling), vectorized GPU RAS sampling, direct `Qwen2Model` forward (skips unused 151k-vocab text `lm_head`), native **BF16** on Ampere+/Hopper/Blackwell, optional `torch.compile`, and an LRU speaker conditioning cache.
- **Zero-Temp-File Multi-Format Streaming**: Continuous in-memory `PyAV` encoding (`mp3`, `wav`, `pcm`, `opus`, `flac`, `aac`) with no per-chunk WAV files, no FFmpeg CLI subprocesses, and no inter-chunk encoder glitches.
- **Decoupled Ray Serve 2.61 Topology**: Separate **CPU Ingress** (`CosyVoiceIngress` via late-bound `@serve.ingress()`) and **GPU/CPU Inference Worker** (`CosyVoiceWorker`, supporting independent autoscaling and **scale-to-zero**).
- **OpenAI SDK Drop-In + Bidirectional WebSocket**: `POST /v1/audio/speech` (buffered, chunked audio, or OpenAI SSE), `GET /v1/models`, `/v1/tts/*`, `/v1/voices`, `WS /v1/audio/speech/stream`, Prometheus `/metrics`, and optional Bearer API key auth.

## Requirements

- **Python 3.14** (pinned in `.python-version`, provisioned automatically by `uv`)
- **[uv](https://docs.astral.sh/uv/)** (`>= 0.14.0` recommended)
- **libsndfile** (`libsndfile1` on Ubuntu/Debian; `libsndfile` via Homebrew on macOS). External `ffmpeg` and `sox` binaries are **no longer required** (bundled inside PyAV wheels).
- **NVIDIA GPU (optional, recommended)**: Linux installs `torch >= 2.16.0` from PyTorch's CUDA 13.5 (`cu135`) index (Turing `sm_75` through Blackwell `sm_120`) and `onnxruntime-gpu >= 1.32.0`. CPU fallback activates automatically when CUDA is unavailable.

## Quick Start

### Local

1. Install Python 3.14 and locked dependencies:

   ```bash
   uv sync
   ```

2. Run the service:

   ```bash
   # Single-node local Ray Serve cluster (binds SERVE_HOST:SERVE_PORT, default 0.0.0.0:8000)
   uv run cosyvoice-serve

   # Deploy onto an existing Ray cluster
   uv run serve run cosyvoice_api:app

   # Declarative production deployment (cluster / KubeRay)
   uv run serve deploy serve_config.yaml

   # Lightweight single-process FastAPI + Uvicorn (no Ray, for debugging)
   uv run cosyvoice-serve --standalone-asgi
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

4. Or with `curl`:

   ```bash
   curl -X POST http://localhost:8000/v1/audio/speech \
     -H "Content-Type: application/json" \
     -d '{"model":"cosyvoice3","input":"Hello from CosyVoice 3.0!","voice":"qwen","response_format":"mp3"}' \
     --output hello.mp3
   ```

### Docker

```bash
docker build -t cosyvoice-ray-serve-api:v1 .

# GPU (requires NVIDIA Container Toolkit; container runs as UID/GID 10001)
docker run -d --gpus all \
  -p 8000:8000 \
  -v /path/to/pretrained_models:/app/pretrained_models \
  -v /path/to/voices:/app/data/voices \
  --name cosyvoice \
  cosyvoice-ray-serve-api:v1

# CPU
docker run -d -p 8000:8000 --name cosyvoice cosyvoice-ray-serve-api:v1
```

> **Security note**: The Ray Dashboard binds to `127.0.0.1:8265` by default inside the container and is **not** exposed publicly. Never bind port `8265` to a public interface without authentication.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/v1/audio/speech` | OpenAI-compatible TTS (`mp3`/`wav`/`pcm`/`opus`/`flac`/`aac`, buffered, raw stream, or SSE; supports `instructions`, `ref_audio`, `ref_text`) |
| `GET` | `/v1/models` | OpenAI-compatible model catalog |
| `POST` | `/v1/tts/zero-shot` | Zero-shot voice cloning (`multipart/form-data`: audio + transcript) |
| `POST` | `/v1/tts/cross-lingual` | Cross-lingual voice cloning (`multipart/form-data`: audio only) |
| `POST` | `/v1/tts/instruct` | Natural-language style/dialect/emotion synthesis (`application/json`) |
| `POST` | `/v1/tts/voice-conversion` | Speech-to-speech voice conversion (`multipart/form-data`) |
| `GET` | `/v1/voices` | List built-in and custom registered voices |
| `POST` | `/v1/voices` | Register a persistent custom voice clip |
| `DELETE` | `/v1/voices/{voice_id}` | Delete a custom voice (built-in voices protected) |
| `WS` | `/v1/audio/speech/stream` | Bidirectional real-time streaming (text deltas in -> audio frames out) |
| `GET` | `/v1/health` | Ingress liveness probe |
| `GET` | `/v1/ready` | Worker readiness probe (supports `scaled_to_zero`) |
| `GET` | `/v1/config` | Active model, precision, cache stats, and deployment topology |
| `GET` | `/metrics` | Prometheus metrics (requests, TTFB, RTF, duration, active streams) |

Interactive OpenAPI 3.1 docs are served at `GET /docs`.

## Development

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests
uv run pytest -v
```

## Documentation

- [API Reference](docs/api.md) — OpenAI compatibility, native `/v1/tts/*`, `/v1/voices`, WebSocket protocol, and error format
- [Architecture](docs/architecture.md) — Decoupled Ray Serve Ingress/Worker design, first-party CosyVoice 3.0 core, and PyAV audio pipeline
- [Deployment Guide](docs/deployment.md) — Environment variables, Docker/CUDA 13.5, `serve_config.yaml`, KubeRay scale-to-zero, and v0.3 -> v1.0 migration

## License

Apache 2.0. See [LICENSE](LICENSE). Model weights are subject to their respective upstream licenses.
