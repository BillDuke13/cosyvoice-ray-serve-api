# API Reference (v1.0.0)

All application routes live under `/v1`, alongside `/metrics` and FastAPI's `/docs` and `/openapi.json`.

- **Base URL**: `http://<host>:<SERVE_PORT>` (`8000` by default locally and in Docker).
- **Authentication**: Optional. When `COSYVOICE_API_KEYS` is set (comma-separated), send `Authorization: Bearer <key>` on `/v1/audio/*`, `/v1/tts/*`, `/v1/voices`, `/v1/models`, and `/v1/config`. WebSocket connections also accept `Sec-WebSocket-Protocol: bearer.<key>` or `?api_key=<key>`. `/v1/health`, `/v1/ready`, and `/metrics` remain unauthenticated for infrastructure probes.
- **CORS & WebSocket Origin Policy**:
  - `CORS_ALLOW_ORIGINS="*"` (default) allows all origins.
  - A comma-separated allowlist restricts browser HTTP CORS and WebSocket `Origin` headers to exact matches.
  - An empty value (`CORS_ALLOW_ORIGINS=""`) disables HTTP CORS headers and enforces WebSocket same-origin matching against the `Host` header (requiring an `http` or `https` scheme, requiring `https` on direct `wss://` upgrades, and rejecting malformed origins with close code `4403`). Non-browser WebSocket clients that omit `Origin` remain allowed.
- **Request Tracing & Size Limits**:
  - Send an optional `X-Request-ID` header matching `^[A-Za-z0-9._-]{1,128}$` (invalid values are replaced with a generated UUID hex). Every HTTP response, including `413` and `500` errors, echoes `X-Request-ID`.
  - Incoming HTTP bodies are bounded by `max_http_request_bytes = floor(AUDIO_MAX_REFERENCE_AUDIO_BYTES * 4 / 3) + 2 MiB` (~35.3 MiB by default). The middleware enforces this limit on both `Content-Length` headers and chunked (`Transfer-Encoding: chunked`) requests, returning HTTP `413` (`payload_too_large`) with `X-Request-ID` and CORS headers.
- **Audio Response Headers** (exposed via `Access-Control-Expose-Headers`):
  - `X-Request-ID`: Correlated request identifier.
  - `X-Audio-Sample-Rate`: Output sample rate (`24000`, or `48000` for `opus`).
  - `X-Audio-Format`: Encoded format (`mp3`, `wav`, `pcm`, `opus`, `flac`, or `aac`).
  - `X-Audio-Duration-Seconds`: Synthesized duration in seconds (buffered responses).
  - `Cache-Control: no-cache` (streaming responses).
- **Supported Audio Formats (`response_format`)**:
  - `mp3` (`audio/mpeg`, continuous LAME stream at 24 kHz)
  - `wav` (`audio/wav`, 24 kHz mono PCM-16; streaming uses RIFF unknown-length header `0xFFFFFFFF`)
  - `pcm` (`audio/pcm`, raw 24 kHz mono signed 16-bit LE — lowest latency)
  - `opus` (`audio/ogg`, 48 kHz mono libopus with incremental Ogg paging — ideal for browsers/WebRTC)
  - `flac` (`audio/flac`, 24 kHz lossless)
  - `aac` (`audio/aac`, 24 kHz ADTS stream)

---

## OpenAI-Compatible Endpoints

### `POST /v1/audio/speech`

Drop-in compatible with OpenAI Python and TypeScript SDKs (`client.audio.speech.create(...)`). Unknown extra JSON fields are ignored so newer SDK parameters do not break requests.

Body (`application/json`):

| Field | Type | Default | Constraints / Description |
| --- | --- | --- | --- |
| `model` | string | `"cosyvoice3"` | Model alias (`cosyvoice3`, `cosyvoice3-rl`, `FunAudioLLM/Fun-CosyVoice3-0.5B-2512`) |
| `input` | string | required | Non-blank text to synthesize (1–10,000 chars). Preserves CosyVoice 3.0 pronunciation/control tags (e.g. `[h][ào]`, `[AY1]`, `[laughter]`) and `<\|endofprompt\|>` markers |
| `voice` | string | `"qwen"` | Registered voice ID from `GET /v1/voices` (ignored if `ref_audio` is provided) |
| `response_format` | enum | `"mp3"` | `mp3` \| `wav` \| `pcm` \| `opus` \| `flac` \| `aac` |
| `speed` | number | `1.0` | Speech rate multiplier in `[0.5, 2.0]` (applied in buffered synthesis) |
| `instructions` | string \| null | `null` | Max 1,000 chars. Natural-language style, dialect, or emotion instruction |
| `stream` | boolean | `false` | Stream audio incrementally as chunks are synthesized |
| `stream_format` | enum | `"audio"` | `"audio"` (raw audio chunks) or `"sse"` (OpenAI `speech.audio.delta` / `speech.audio.done` SSE events; setting `"sse"` activates streaming even when `stream` is omitted or `false`) |
| `ref_audio` | string \| null | `null` | Optional inline base64 or `data:audio/...;base64,...` reference clip (max 40,000,000 base64 chars; decoded bytes capped by `AUDIO_MAX_REFERENCE_AUDIO_BYTES`, returning `413` if exceeded) |
| `ref_text` | string \| null | `null` | Max 2,000 chars. Optional transcript of `ref_audio` (or override for a registered voice) |
| `seed` | integer \| null | `null` | Optional deterministic random seed in `[0, 2147483647]` |

**Mode Routing Precedence**:
1. If `instructions` is non-empty -> **Instruct** mode (auto-wraps as `You are a helpful assistant. <instructions><|endofprompt|>` unless `<|endofprompt|>` is already present).
2. Else if `ref_text` is non-empty (or the selected registered voice has a stored `reference_text`) -> **Zero-Shot** mode.
3. Else -> **Cross-Lingual** mode (normalizes and splits paragraphs per segment before prepending `<|endofprompt|>`).

**Streaming Error Behavior**:
- Errors before the first synthesized audio chunk (validation, missing voice, worker unavailable) return standard HTTP `4xx`/`503` JSON error envelopes before committing HTTP `200`.
- Mid-stream errors in `stream_format: "sse"` emit `event: error` with `{"type": "error", "error": {"message": "...", "type": "..."}}`.
- Mid-stream errors in raw audio streaming abort the stream so ASGI/HTTP clients detect truncation.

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
    "stream_format": "sse"
  }'
```

### `GET /v1/models`

Returns available model identifiers in OpenAI list format (`{"object": "list", "data": [...]}`), including `cosyvoice3`, `cosyvoice3-<variant>` (`rl` or `base`), and the configured `COSYVOICE_MODEL_ID` with engine metadata.

---

## CosyVoice 3.0 Native Endpoints

### `POST /v1/tts/zero-shot`

Clone any speaker from an uploaded audio clip and transcript (`multipart/form-data`).

| Field | Type | Required | Default | Constraints / Notes |
| --- | --- | --- | --- | --- |
| `text` | string | yes | - | Non-blank target text (1–10,000 chars) |
| `reference_text` | string | yes | - | Non-blank transcript of `reference_audio` (1–2,000 chars) |
| `reference_audio` | file | yes | - | Any PyAV-decodable audio (WAV/MP3/FLAC/OGG/M4A/Opus; 0.1s–30.0s, max `AUDIO_MAX_REFERENCE_AUDIO_BYTES`) |
| `response_format` | enum | no | `"mp3"` | Output format |
| `speed` | float | no | `1.0` | `[0.5, 2.0]` |
| `stream` | boolean | no | `false` | Stream audio chunks |
| `seed` | integer | no | `null` | `[0, 2147483647]` |

### `POST /v1/tts/cross-lingual`

Clone a speaker from an uploaded clip without a transcript (`multipart/form-data`). Supports 9 languages and 18+ Chinese dialects.

Fields: `text` (1–10,000 chars), `reference_audio`, `response_format`, `speed` (`[0.5, 2.0]`), `stream`, `seed` (`[0, 2147483647]`).

### `POST /v1/tts/instruct`

Instruction-driven style, dialect, or emotion synthesis over a registered voice (`application/json`).

Fields: `text` (1–10,000 chars), `instruction` (1–1,000 chars), `voice` (default `"qwen"`), `response_format`, `speed` (`[0.5, 2.0]`), `stream`, `seed` (`[0, 2147483647]`).

### `POST /v1/tts/voice-conversion`

Convert the timbre of `source_audio` into a target speaker (`multipart/form-data`).

Fields: `source_audio` (required), `voice` (optional registered voice ID), `reference_audio` (optional uploaded target clip), `response_format`, `speed` (`[0.5, 2.0]`), `stream`.

If `reference_audio` is provided, it takes precedence over `voice`. If neither is provided, the service uses `COSYVOICE_DEFAULT_VOICE` (`qwen`).

---

## Voice Management

### `GET /v1/voices`

Lists all built-in (`assets/voices/*.wav`) and custom registered voices (`data/voices/`), returning `{"voices": [...], "default_voice": "qwen"}`. Each voice entry reports `voice_id`, `source` (`"builtin"` or `"custom"`), `has_reference_text`, `reference_text`, `description`, `content_sha256`, and `created_at`.

### `POST /v1/voices`

Register or overwrite a persistent custom voice (`multipart/form-data`). Returns HTTP `201 Created` with the saved `VoiceInfo` object and evicts any prior worker speaker-cache entry for that `voice_id`.

| Field | Type | Required | Constraints / Notes |
| --- | --- | --- | --- |
| `voice_id` | string | yes | `^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$` (overwriting a built-in voice returns `403`) |
| `reference_audio` | file | yes | Decoded and validated upfront (0.1s–30.0s, max `AUDIO_MAX_REFERENCE_AUDIO_BYTES`) |
| `reference_text` | string | no | Optional transcript (max 2,000 chars; activates automatic zero-shot mode when used via `/v1/audio/speech`) |
| `description` | string | no | Human-readable label (max 500 chars) |

Total custom voices are capped by `AUDIO_MAX_CUSTOM_VOICES` (default `256`).

### `DELETE /v1/voices/{voice_id}`

Deletes a custom voice and evicts its precomputed speaker conditioning entry from the worker LRU cache, returning `{"voice_id": "...", "deleted": true, "evicted_cache_entries": <int>}`. Returns `400` for invalid IDs, `403` for built-in voices, and `404` for unknown IDs.

---

## Bidirectional Streaming WebSocket

### `WS /v1/audio/speech/stream`

Exposes CosyVoice 3.0's native **bi-streaming** (`inference_bistream`): stream LLM text tokens in while receiving synthesized audio frames concurrently.

#### Handshake, Limits & Close Codes

- **Auth**: `Authorization: Bearer <key>`, `Sec-WebSocket-Protocol: bearer.<key>`, or `?api_key=<key>` (unauthorized closes with `4401`).
- **Origin**: Validated before `accept()` (forbidden or malformed `Origin` closes with `4403`).
- **Timeouts**: `15s` to receive `session.start` (closes with `1008`); `60s` idle timeout between `text.delta` frames before `text.done`.
- **Text Bounds**: Max `2,000` characters per `text.delta` frame; max `20,000` characters total per session.
- **Validation & Payload Close Codes**: Invalid JSON, invalid `session.start` fields, or unknown voice close with `1003` (Pydantic validation errors omit raw input values so oversized payloads are never echoed back). Oversized `ref_audio` closes with `1009`.

#### Client -> Server Frames (JSON)

1. **Start session** (must be the first frame):
   ```json
   {
     "type": "session.start",
     "voice": "qwen",
     "response_format": "pcm",
     "encoding": "binary",
     "speed": 1.0,
     "instructions": null,
     "ref_audio": null,
     "ref_text": null,
     "seed": null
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

- `{"type": "session.started", "session_id": "...", "sample_rate": 24000, "response_format": "pcm", "encoding": "binary"}` (`sample_rate` is `48000` when `response_format == "opus"`).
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

- `GET /v1/health`: Returns `200 {"status": "ok", "version": "1.0.0", "timestamp": "..."}` on a live Ingress.
- `GET /v1/ready`: Checks Worker readiness without waking a scaled-to-zero deployment (uses Ray Serve control-plane status with a 1s cache). Returns `200` with `status: "ready"` or `"scaled_to_zero"`, or `503` with `status: "unhealthy"`.
- `GET /v1/config`: Returns active version, engine, model ID/variant/source, device, precision, sample rates, default/available voices, supported formats, speaker cache counters (`entries`, `hits`, `misses`, `maxsize`), and deployment topology.
- `GET /metrics`: Prometheus exposition format exporting:
  - `cosyvoice_requests_total` (`endpoint`, `mode`, `audio_format`, `status`)
  - `cosyvoice_request_duration_seconds` (`endpoint`, `mode`, `stream`)
  - `cosyvoice_ttfb_seconds` (`mode`, `stream`)
  - `cosyvoice_rtf` (`mode`)
  - `cosyvoice_audio_duration_seconds` (`mode`)
  - `cosyvoice_active_streams` (gauge)

## Error Format

All HTTP errors return OpenAI's structured error envelope:

```json
{
  "error": {
    "message": "Voice 'unknown' not found.",
    "type": "not_found_error",
    "code": "404"
  }
}
```

| HTTP Status | `error.type` |
| --- | --- |
| `400` | `invalid_request_error` |
| `401` | `authentication_error` |
| `403` | `permission_error` |
| `404` | `not_found_error` |
| `413` | `payload_too_large` |
| `422` | `validation_error` |
| `503` | `service_unavailable` |
| `5xx` | `server_error` |
