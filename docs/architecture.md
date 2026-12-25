# Architecture (v1.0.0)

## Design Overview

`cosyvoice-ray-serve-api` v1.0.0 separates HTTP/WebSocket handling, audio transcoding, model orchestration, and neural network execution into clean, strictly-typed layers under `src/cosyvoice_api/`:

```mermaid
flowchart LR
    Client["Client (OpenAI SDK / HTTP / WS)"] --> Ingress["CosyVoiceIngress (CPU)\nRay Serve Late-Bound @serve.ingress()\nFastAPI + Auth + VoiceStore + PyAV Codec"]
    Ingress -- "DeploymentHandle.options(stream=True)" --> Worker["CosyVoiceWorker (GPU / CPU)\nAutoscaling + Scale-to-Zero + check_health()"]
    Ingress -. "ray.util.queue.Queue\n(Bi-streaming Text Deltas)" .-> Worker
    Worker --> Engine["CosyVoice3Engine (TTSEngine Protocol)\nLRU SpeakerConditioningCache + Dual-Hub Loader"]
    Engine --> Pipeline["CosyVoice3Pipeline (models/cosyvoice3/)\nEvent-Driven Condition Signaling + BF16/FP16 + torch.compile"]
```

## Package Boundaries

| Package / Module | Responsibility |
| --- | --- |
| `cosyvoice_api.config` | Hierarchical `pydantic-settings` configuration (`ModelSettings`, `AudioSettings`, `IngressSettings`, `WorkerSettings`, `Settings`). |
| `cosyvoice_api.observability` | `structlog` JSON/console logging, `X-Request-ID` context propagation, and `prometheus_client` telemetry. |
| `cosyvoice_api.models.cosyvoice3` | First-party, pure-inference CosyVoice 3.0 implementation (`CosyVoice3LM`, `CausalMaskedDiffWithDiT`, `DiT`, `CausalHiFTGenerator`, ONNX S3Tokenizer + CAM++, pure-PyTorch Whisper/Flow/Kaldi feature extractors, vectorized RAS sampling, event-driven pipeline). |
| `cosyvoice_api.engine` | Pluggable `TTSEngine` protocol, dual-hub `FileLock` downloader (HuggingFace + ModelScope), thread-safe LRU `SpeakerConditioningCache`, and `CosyVoice3Engine`. |
| `cosyvoice_api.audio` | Zero-temp-file in-memory `PyAV` + `soxr` decoder (with 30s streaming cap) and continuous `StreamingAudioEncoder` supporting `mp3`, `wav`, `pcm`, `opus`, `flac`, and `aac`. |
| `cosyvoice_api.voices` | `VoiceStore` managing built-in voices (`assets/voices/*.wav`) and custom persistent voices (`data/voices/`) with upfront decode verification and SHA-256 content addressing. |
| `cosyvoice_api.api` | Strongly-typed Pydantic v2 schemas, optional Bearer auth, OpenAI `/v1/audio/speech` + `/v1/models`, native `/v1/tts/*`, `/v1/voices`, `WS /v1/audio/speech/stream`, and `/v1/{health,ready,config}` + `/metrics`. |
| `cosyvoice_api.serve` | Decoupled `CosyVoiceIngress` (CPU) and `CosyVoiceWorker` (GPU/CPU) Ray Serve 2.61 deployments, `WorkerClient` abstraction (`RayWorkerClient` & `LocalWorkerClient`), and `build_app()`. |
| `cosyvoice_api.cli` | `cosyvoice-serve` / `python -m cosyvoice_api` CLI supporting Ray Serve and `--standalone-asgi`. |

## Key Engineering Improvements in First-Party `models/cosyvoice3/`

1. **Transformers 5.27+ Compatibility (`llm.py`)**:
   - Replaces upstream `Qwen2Encoder.forward_one_step`'s frozen-width mask (`masks[:, -1, :]`, upstream `#1953`) with a full-width boolean mask sized from `DynamicCache.get_seq_length() + seq_len` plus explicit `cache_position`.
   - Calls `Qwen2ForCausalLM.model` (`Qwen2Model`) directly instead of `Qwen2ForCausalLM.forward(..., output_hidden_states=True)`, producing bit-identical hidden states while skipping the unused 151,936-vocab text `lm_head` matmul on every speech token step.
   - Updates `inference_bistream` to use `DynamicCache.get_seq_length()` and dynamically resolve `<|endofprompt|>` token ID from the tokenizer.
2. **RL Checkpoint Support (`llm.rl.pt`)**:
   - Defaults to the RL post-trained checkpoint bundled in `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` (`COSYVOICE_LLM_VARIANT=rl`), with seamless switching to `llm.pt` (`base`).
3. **Zero Legacy Dependency Baggage (`dit.py`, `flow.py`, `features.py`, `hift.py`)**:
   - Eliminates `matcha-tts`, `torchaudio`, `torchcodec`, `openai-whisper`, `diffusers`, `x-transformers`, `hyperpyyaml`, `omegaconf`, `hydra-core`, `conformer`, and `tiktoken`.
   - Implements exact interleaved partial `RotaryEmbedding` (preserving `rotary_embed.inv_freq` checkpoint parity), pure-PyTorch Whisper 128-mel, Flow 80-mel, and Kaldi 80-bin Fbank feature extractors.
   - Pins `CausalConvRNNF0Predictor` to `torch.float64` once at load time for causal streaming stability without per-request casts.
4. **Event-Driven Streaming & Modern Precision (`pipeline.py`, `sampling.py`)**:
   - Replaces `time.sleep(0.1)` busy-wait loops with `threading.Condition` notifications between LLM token generation and Flow+HiFT vocoding.
   - Vectorizes `nucleus_sampling` / `ras_sampling` via `torch.topk` + `torch.cumsum` on device.
   - Uses `torch.amp.autocast("cuda", dtype=...)` defaulting to **BF16** on Ampere+/Hopper/Blackwell (compute capability ≥ 8.0), **FP16** on Turing, and **FP32** on CPU.

## Decoupled Ray Serve 2.61 Execution Model

- **`CosyVoiceIngress` (CPU, `num_gpus=0`)**: Uses Ray Serve 2.61's late-bound `@serve.ingress()` + `__serve_build_asgi_app__`, avoiding cloudpickle serialization of FastAPI/Pydantic objects at import time. Handles HTTP/WS I/O, auth, upload bounds, voice registry, and PyAV audio transcoding without occupying GPU concurrency slots.
- **`CosyVoiceWorker` (GPU/CPU)**: Scales independently from Ingress (`WORKER_MIN_REPLICAS=0` enables GPU scale-to-zero with `WORKER_DOWNSCALE_TO_ZERO_DELAY_S`). Streams float32 PCM chunks back over `DeploymentHandle.options(stream=True)` and accepts bidirectional text deltas over a bounded `ray.util.queue.Queue`.
- **Speaker Conditioning LRU Cache**: Worker replicas cache `(speech_token, speech_feat, speaker_embedding)` keyed by `(voice_id, content_sha256)`, avoiding repeated ONNX + DSP passes for built-in, registered, and repeated reference clips.
