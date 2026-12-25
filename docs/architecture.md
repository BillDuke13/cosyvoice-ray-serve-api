# Architecture (v1.0.0)

## Design Overview

`cosyvoice-ray-serve-api` v1.0.0 separates HTTP/WebSocket handling, audio transcoding, model orchestration, and neural network execution into strictly typed layers under `src/cosyvoice_api/`:

```mermaid
flowchart LR
    Client["Client (OpenAI SDK / HTTP / WS)"] --> Ingress["CosyVoiceIngress (CPU, zero-ML)\nRay Serve Late-Bound @serve.ingress()\nFastAPI + Auth + VoiceStore + PyAV Codec"]
    Ingress -- "DeploymentHandle.options(stream=True)" --> Worker["CosyVoiceWorker (GPU / CPU)\nAutoscaling + Scale-to-Zero + check_health()"]
    Ingress -. "ray.util.queue.Queue (num_cpus=0)\nBi-streaming Text Deltas" .-> Worker
    Worker --> Engine["CosyVoice3Engine (TTSEngine Protocol)\nLRU SpeakerConditioningCache + Dual-Hub Loader"]
    Engine --> Pipeline["CosyVoice3Pipeline (models/cosyvoice3/)\nEvent-Driven Condition Signaling + BF16/FP16 + torch.compile"]
```

## Package Boundaries

| Package / Module | Responsibility |
| --- | --- |
| `cosyvoice_api.config` | Hierarchical `pydantic-settings` configuration (`ModelSettings`, `AudioSettings`, `IngressSettings`, `WorkerSettings`, `Settings`) with `.env` support and replica bound validation. |
| `cosyvoice_api.observability` | `structlog` JSON/console logging, `X-Request-ID` `ContextVar` injection, and 6 `prometheus_client` metrics. |
| `cosyvoice_api.models.cosyvoice3` | First-party pure-inference CosyVoice 3.0 implementation (`CosyVoice3LM`, `CausalMaskedDiffWithDiT`, `DiT`, `CausalHiFTGenerator`, ONNX S3Tokenizer + CAM++, pure-PyTorch Whisper/Flow/Kaldi feature extractors, vectorized RAS sampling, text frontend, event-driven pipeline). |
| `cosyvoice_api.engine` | Pluggable `TTSEngine` protocol, lazy package exports (so CPU Ingress stays ML-free), dual-hub `FileLock` downloader (HuggingFace -> ModelScope), thread-safe LRU `SpeakerConditioningCache`, and `CosyVoice3Engine`. |
| `cosyvoice_api.audio` | Zero-temp-file in-memory `PyAV` + `soxr` decoder (with 0.1s–30s streaming duration bounds and forged sample-rate guards) and thread-safe continuous `StreamingAudioEncoder` for `mp3`, `wav`, `pcm`, `opus`, `flac`, and `aac`. |
| `cosyvoice_api.voices` | `VoiceStore` managing built-in voices (`assets/voices/*.wav`) and custom persistent voices (`data/voices/`) with upfront decode verification and SHA-256 content addressing. |
| `cosyvoice_api.api` | Pydantic v2 schemas, Bearer/Origin auth, ASGI size-limit and request-ID middleware, `_ClosingStreamingResponse` disconnect cleanup, OpenAI `/v1/audio/speech` + `/v1/models`, native `/v1/tts/*`, `/v1/voices`, `WS /v1/audio/speech/stream`, `/v1/{health,ready,config}`, and `/metrics`. |
| `cosyvoice_api.serve` | Decoupled `CosyVoiceIngress` (CPU) and `CosyVoiceWorker` (GPU/CPU) Ray Serve 2.61 deployments, `WorkerClient` abstraction (`RayWorkerClient` and `LocalWorkerClient`), `build_app()`, and `build_app_from_args()`. |
| `cosyvoice_api.cli` | `cosyvoice-serve` / `python -m cosyvoice_api` CLI supporting Ray Serve (standalone or attached via `RAY_ADDRESS`) and `--standalone-asgi`. |

## First-Party `models/cosyvoice3/` Runtime

1. **Transformers 5.27+ & Exact Checkpoint Parity (`llm.py`)**:
   - Instantiates `Qwen2ForCausalLM` directly from `CosyVoice-BlankEN/config.json` without reading unused `model.safetensors`, then loads 100% of weights from `llm.rl.pt` or `llm.pt`. Verified exact key parity against `FunAudioLLM/Fun-CosyVoice3-0.5B-2512`: `llm.rl.pt` / `llm.pt` (`293/293`), `flow.pt` (`330/330`), and `hift.pt` (`328/328`).
   - Calls `preserve_fp32_rotary()` after casting weights to BF16/FP16 so `rotary_emb.inv_freq` remains in FP32, matching Transformers 5.27+ numerical precision.
   - Replaces upstream `Qwen2Encoder.forward_one_step`'s frozen-width mask (`masks[:, -1, :]`, upstream `#1953`) with a full-width boolean mask sized from `DynamicCache.get_seq_length() + seq_len` plus explicit `cache_position`.
   - Calls `Qwen2Model` (`self.model.model`) directly instead of `Qwen2ForCausalLM.forward(..., output_hidden_states=True)`, producing bit-identical hidden states while skipping the unused 151,936-vocab text `lm_head` projection on every speech token step.
   - Updates `inference_bistream` to use `DynamicCache.get_seq_length()` and dynamically resolve the `<|endofprompt|>` token ID from the tokenizer.
2. **RL Checkpoint Default (`llm.rl.pt`)**:
   - Defaults to the official RL post-trained checkpoint (`COSYVOICE_LLM_VARIANT=rl`) and supports switching to `llm.pt` (`COSYVOICE_LLM_VARIANT=base`).
3. **Zero Legacy Dependency Baggage (`dit.py`, `flow.py`, `features.py`, `hift.py`, `text_frontend.py`)**:
   - Removes `matcha-tts`, `torchaudio`, `torchcodec`, `openai-whisper`, `diffusers`, `x-transformers`, `hyperpyyaml`, `omegaconf`, `hydra-core`, `conformer`, and `tiktoken`.
   - Implements exact interleaved partial `RotaryEmbedding` (preserving `rotary_embed.inv_freq` checkpoint parity) and pure-PyTorch Whisper 128-mel, Flow 80-mel, and Kaldi 80-bin Fbank feature extractors.
   - Pins `CausalConvRNNF0Predictor` to `torch.float64` once at load time for causal streaming stability without per-request casts.
   - Masks CosyVoice 3.0 bracketed phoneme/control spans (such as `[AY1]`, `[UW2]`, `[h][ào]`, and `[laughter]`) with collision-safe alphabetic sentinels during WeText and `spell_out_numbers()` normalization, restoring them verbatim before paragraph splitting. Passes `<|...|>` prompt markers through unchanged.
4. **Event-Driven Streaming & Modern Precision (`pipeline.py`, `sampling.py`)**:
   - Replaces `time.sleep(0.1)` polling loops with `threading.Condition` notifications between LLM token generation and Flow+HiFT vocoding.
   - Vectorizes `nucleus_sampling` / `ras_sampling` via `torch.topk` and `torch.cumsum` on device.
   - Uses `torch.amp.autocast("cuda", dtype=...)` defaulting to **BF16** on Ampere+/Hopper/Blackwell (compute capability >= 8.0), **FP16** on Turing, and **FP32** on CPU.

## Decoupled Ray Serve 2.61 Execution Model & Reliability

- **Zero-ML `CosyVoiceIngress` (CPU, `num_gpus=0`)**: Uses Ray Serve 2.61 late-bound `@serve.ingress()` + `__serve_build_asgi_app__`, avoiding cloudpickle serialization of FastAPI/Pydantic graphs at import time. Lazy exports in `cosyvoice_api.engine` ensure importing `CosyVoiceIngress` loads zero `torch`, `transformers`, or `onnxruntime` modules.
- **Independent `CosyVoiceWorker` (GPU/CPU)**: Scales independently from Ingress (`WORKER_MIN_REPLICAS=0` enables scale-to-zero with `WORKER_DOWNSCALE_TO_ZERO_DELAY_S`). `build_worker_actor_options()` inspects `ray.cluster_resources()` when Ray is active and preserves `WORKER_NUM_GPUS` / `RAY_ADDRESS` during offline `serve deploy` graph construction. `reconfigure(user_config)` supports live `speaker_cache_size` updates without restarting replicas.
- **`args:` Forwarding (`build_app_from_args`)**: Forwards `serve_config.yaml` `args:` overrides as `settings_overrides` into bound Ingress and Worker deployments so remote replicas apply overrides while resolving local `root_dir` paths cleanly.
- **Deterministic Teardown & Backpressure**:
  - **HTTP Disconnect Cleanup**: `_ClosingStreamingResponse` explicitly awaits `aclose()` on both `body_iterator` and the upstream worker iterator in `finally:`, preventing suspended generator leaks, `LocalWorkerClient._lock` deadlocks, dangling GPU jobs, and `cosyvoice_active_streams` drift on mid-send or pre-start disconnects.
  - **Thread-Safe Audio Encoding**: `StreamingAudioEncoder` guards `encode_chunk()`, `finalize()`, and `close()` with a `threading.Lock` so cancelled `asyncio.to_thread()` calls cannot race with native PyAV `container.close()`.
  - **Bi-Streaming Queue Transport**: `RayWorkerClient.bistream()` creates `ray.util.queue.Queue(maxsize=64, actor_options={"num_cpus": 0})`, enqueues the normal-path `None` EOF sentinel without a short timeout under full-queue backpressure, cleans up `pump_task` via `asyncio.wait` without masking worker exceptions, and always calls `ray_queue.shutdown(force=True)` even if `.options()` or `.remote()` fails. `CosyVoiceWorkerImpl.bistream()` refreshes its text idle timer after each yielded delta finishes synthesis.
  - **Bounded HTTP Middleware**: `RequestContextAndSizeLimitMiddleware` sits inside `CORSMiddleware`, raises `_PayloadTooLargeError(BaseException)` so oversized chunked bodies bypass FastAPI/`python-multipart` `400` wrapping and return `413` with `X-Request-ID` and CORS headers, and re-raises mid-stream exceptions once `http.response.start` has been sent.
- **Speaker Conditioning LRU Cache**: Worker replicas cache `(speech_token, speech_feat, speaker_embedding)` keyed by `(voice_id, content_sha256)`, avoiding repeated ONNX + DSP passes for built-in, registered, and repeated reference clips.
