# API Reference (v1.0.0)

All endpoints live under `/v1` (plus `/metrics` and FastAPI's `/docs` / `/openapi.json`).

- **Base URL**: `http://<host>:<SERVE_PORT>` (`8000` by default locally and in Docker)
- **Authentication**: Optional. When `COSYVOICE_API_KEYS` is set (comma-separated), send `Authorization: Bearer <key>` on `/v1/audio/*`, `/v1/tts/*`, `/v1/voices`, `/v1/models`, and `/v1/config` (WebSocket also supports `Sec-WebSocket-Protocol: bearer.<key>` or `?api_key=<key>`, plus `Origin` checks when `CORS_ALLOW_ORIGINS` is restricted). `/v1/health`, `/v1/ready`, and `/metrics` remain unauthenticated for probes.
- **Request Tracing**: Pass an optional `X-Request-ID` header (`[A-Za-z0-9._-]{1,128}`); every response (including `413`/`500` errors) echoes `X-Request-ID`.
- **Supported Audio Formats (`response_format`)**:
  - `mp3` (`audio/mpeg`, continuous LAME stream)
  - `wav` (`audio/wav`, 24 kHz mono PCM-16; streaming uses RIFF unknown-length header `0xFFFFFFFF`)
  - `pcm` (`audio/pcm`, raw 24 kHz mono signed 16-bit LE — lowest latency)
  - `opus` (`audio/ogg`, 48 kHz mono libopus — ideal for WebRTC/browsers)
  - `flac` (`audio/flac`, lossless)
  - `aac` (`audio/aac`, ADTS stream)

---

## OpenAI-Compatible Endpoints

### `POST /v1/audio/speech`

Drop-in compatible with the OpenAI Python/TypeScript SDKs (`client.audio.speech.create(...)`).

Body (`application/json`):

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | string | `"cosyvoice3"` | Model alias (`cosyvoice3`, `cosyvoice3-rl`, `FunAudioLLM/Fun-CosyVoice3-0.5B-2512`) |
| `input` | string | required | Text to synthesize (1–10,000 chars). Supports CosyVoice 3.0 pronunciation inpainting (e.g. `[h][ào]`, `[AY1]`) |
| `voice` | string | `"qwen"` | Registered voice ID (from `GET /v1/voices`) |
| `response_format` | enum | `"mp3"` | `mp3` \| `wav` \| `pcm` \| `opus` \| `flac` \| `aac` |
| `speed` | number | `1.0` | Speech rate multiplier in `[0.5, 2.0]` (buffered mode) |
| `instructions` | string \| null | `null` | Natural-language style, dialect, or emotion instruction (routes to `instruct2`) |
| `stream` | boolean | `false` | Stream audio incrementally as chunks are synthesized |
| `stream_format` | enum | `"audio"` | `"audio"` (raw audio chunks) or `"sse"` (OpenAI `speech.audio.delta` / `speech.audio.done` SSE events) |
| `ref_audio` | string \| null | `null` | Optional inline base64 or `data:audio/...;base64,...` reference clip for ad-hoc cloning |
| `ref_text` | string \| null | `null` | Optional transcript of `ref_audio` (activates zero-shot mode) |
| `seed` | integer \| null | `null` | Optional deterministic random seed |

```bash
# Buffered MP3 with style instruction
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "cosyvoice3",
    "voice": "qwen",
    "input": "今天天气真不错，我们去公园散步吧！",
    "instructions": "请用四川话开心地说。",
    "response_format": "mp3"
  }' --output out.mp3

# Streaming SSE
curl -N -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "cosyvoice3",
    "voice": "qwen",
    "input": "Streaming over Server-Sent Events.",
    "response_format": "pcm",
    "stream": true,
    "stream_format": "sse"
  }'
```

### `GET /v1/models`

Returns available model identifiers in OpenAI list format (`{"object": "list", "data": [...]}`).

---

## CosyVoice 3.0 Native Endpoints

### `POST /v1/tts/zero-shot`

Clone any speaker from an uploaded audio clip + transcript (`multipart/form-data`).

| Field | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `text` | string | yes | - | Target text to synthesize |
| `reference_text` | string | yes | - | Transcript of `reference_audio` |
| `reference_audio` | file | yes | - | Any PyAV-decodable audio (WAV/MP3/FLAC/OGG/M4A/Opus; capped at 30s) |
| `response_format` | enum | no | `"mp3"` | Output format |
| `speed` | float | no | `1.0` | `[0.5, 2.0]` |
| `stream` | boolean | no | `false` | Stream audio chunks |
| `seed` | integer | no | `null` | Deterministic seed |

### `POST /v1/tts/cross-lingual`

Clone a speaker from an uploaded clip without requiring a transcript (`multipart/form-data`). Supports 9 languages and 18+ Chinese dialects.

Fields: `text`, `reference_audio`, `response_format`, `speed`, `stream`, `seed`.

### `POST /v1/tts/instruct`

Instruction-driven style, dialect, or emotion synthesis over a registered voice (`application/json`).

Fields: `text`, `instruction`, `voice` (default `"qwen"`), `response_format`, `speed`, `stream`, `seed`.

### `POST /v1/tts/voice-conversion`

Convert the timbre of `source_audio` into a registered `voice` or uploaded `reference_audio` (`multipart/form-data`).

Fields: `source_audio` (required), `voice` (optional), `reference_audio` (optional), `response_format`, `speed`, `stream`.

---

## Voice Management

### `GET /v1/voices`

Lists all built-in (`assets/voices/*.wav`) and custom registered voices (`data/voices/`).

### `POST /v1/voices`

Register a reusable custom voice (`multipart/form-data`):

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `voice_id` | string | yes | `^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$` (cannot overwrite built-in voices) |
| `reference_audio` | file | yes | Decoded and validated upfront |
| `reference_text` | string | no | Optional transcript (enables automatic zero-shot mode when used via `/v1/audio/speech`) |
| `description` | string | no | Human-readable label |

### `DELETE /v1/voices/{voice_id}`

Deletes a custom voice and evicts its precomputed speaker conditioning entry from the worker LRU cache. Returns `403` for built-in voices and `404` for unknown IDs.

---

## Bidirectional Streaming WebSocket

### `WS /v1/audio/speech/stream`

Exposes CosyVoice 3.0's native **bi-streaming** (`inference_bistream`): stream LLM text tokens in while receiving synthesized audio frames out concurrently.

#### Client -> Server Frames (JSON)

1. **Start session** (must be the first frame):
   ```json
   {
     "type": "session.start",
     "voice": "qwen",
     "response_format": "pcm",
     "encoding": "binary",
     "speed": 1.0,
     "instructions": null
   }
   ```
2. **Stream text chunks** (zero or more):
   ```json
   {"type": "text.delta", "text": "你好，"}
   {"type": "text.delta", "text": "这是实时双向流式语音合成。"}
   ```
3. **End text stream**:
   ```json
   {"type": "text.done"}
   ```
4. **Optional early abort**:
   ```json
   {"type": "session.cancel"}
   ```

#### Server -> Client Frames

- `{"type": "session.started", "session_id": "...", "sample_rate": 24000, "response_format": "pcm", "encoding": "binary"}`
- Binary WebSocket frames containing encoded audio (or `{"type": "audio.delta", "audio": "<base64>"}` when `encoding == "base64"`).
- `{"type": "session.done", "session_id": "...", "metrics": {"ttfb_ms": 182.4, "audio_duration_s": 3.45, "elapsed_s": 1.12, "rtf": 0.325}}`
- On error: `{"type": "error", "error": {"message": "...", "type": "..."}}`

#### Python WebSocket Example

```python
import asyncio, json, websockets


async def main():
    async with websockets.connect("ws://localhost:8000/v1/audio/speech/stream") as ws:
        await ws.send(
            json.dumps({"type": "session.start", "voice": "qwen", "response_format": "pcm"})
        )
        print("Started:", await ws.recv())

        async def send_text():
            for delta in ["你好，", "欢迎使用", "双向流式语音合成。"]:
                await ws.send(json.dumps({"type": "text.delta", "text": delta}))
                await asyncio.sleep(0.05)
            await ws.send(json.dumps({"type": "text.done"}))

        sender = asyncio.create_task(send_text())
        pcm_out = bytearray()
        async for msg in ws:
            if isinstance(msg, bytes):
                pcm_out.extend(msg)
            else:
                event = json.loads(msg)
                if event["type"] in {"session.done", "error"}:
                    print("Done:", event)
                    break
        await sender
        with open("streamed.pcm", "wb") as f:
            f.write(pcm_out)


asyncio.run(main())
```

---

## Operational Endpoints

- `GET /v1/health`: Always returns `200 {"status": "ok", "version": "1.0.0", "timestamp": "..."}` on a live Ingress.
- `GET /v1/ready`: Checks Worker status (`200` with `status: "ready"` or `"scaled_to_zero"`; `503` with `status: "unhealthy"`).
- `GET /v1/config`: Returns active model, variant (`rl`/`base`), precision, sample rate, cache hit/miss stats, and deployment topology.
- `GET /metrics`: Prometheus exposition format (`cosyvoice_requests_total`, `cosyvoice_ttfb_seconds`, `cosyvoice_rtf`, `cosyvoice_audio_duration_seconds`, `cosyvoice_active_streams`).

## Error Format

All HTTP errors follow OpenAI's structured error envelope:

```json
{
  "error": {
    "message": "Voice 'unknown' not found.",
    "type": "not_found_error",
    "code": "404"
  }
}
```
