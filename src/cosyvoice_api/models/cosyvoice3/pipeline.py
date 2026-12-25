"""Event-driven pure-inference CosyVoice 3.0 pipeline.

Key improvements over upstream CosyVoice3Model:
- Replaces ``time.sleep(0.1)`` busy-polling with ``threading.Condition`` signaling (lower TTFB).
- Uses modern ``torch.amp.autocast`` supporting native BF16 on Ampere+/Hopper/Blackwell GPUs.
- Supports selecting ``llm.rl.pt`` (default RL post-trained weights) or ``llm.pt`` (base).
- Eliminates per-request ``torch.cuda.empty_cache()`` overhead.
- Supports cooperative cancellation via ``threading.Event`` and optional ``torch.compile``.
"""

from __future__ import annotations

import logging
import math
import random
import threading
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from cosyvoice_api.models.cosyvoice3.config import CosyVoice3Config
from cosyvoice_api.models.cosyvoice3.flow import CausalMaskedDiffWithDiT
from cosyvoice_api.models.cosyvoice3.hift import CausalHiFTGenerator, normalize_hift_state_dict
from cosyvoice_api.models.cosyvoice3.llm import CosyVoice3LM, Qwen2Encoder
from cosyvoice_api.models.cosyvoice3.onnx_frontend import CosyVoice3OnnxFrontend
from cosyvoice_api.models.cosyvoice3.text_frontend import CosyVoice3TextFrontend
from cosyvoice_api.models.cosyvoice3.tokenizer import CosyVoice3Tokenizer
from cosyvoice_api.types import CompileMode, LLMVariant, PrecisionMode

logger = logging.getLogger(__name__)

_END_OF_PROMPT = "<|endofprompt|>"
_DEFAULT_PROMPT_PREFIX = f"You are a helpful assistant.{_END_OF_PROMPT}"


class _StopSignal:
    """Per-segment cancellation signal that observes an external stop_event without mutating it."""

    def __init__(self, parent: threading.Event | None = None) -> None:
        self._parent = parent
        self._local = threading.Event()

    def is_set(self) -> bool:
        return self._local.is_set() or (self._parent is not None and self._parent.is_set())

    def cancel_local(self) -> None:
        self._local.set()


@dataclass(frozen=True, slots=True)
class SpeakerFeatures:
    """Precomputed CPU tensors conditioning Flow & LLM for a reference speaker."""

    speech_token: torch.Tensor  # (1, T_tok) int32
    speech_feat: torch.Tensor  # (1, 2 * T_tok, 80) float32
    embedding: torch.Tensor  # (1, 192) float32
    prompt_text: str | None = None


def resolve_autocast_dtype(device: torch.device, precision: PrecisionMode) -> torch.dtype:
    """Choose the optimal inference autocast dtype for the target device."""
    if device.type != "cuda":
        return torch.float32
    if precision == "fp32":
        return torch.float32
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    # auto: prefer BF16 on Ampere+ (compute capability >= 8.0), FP16 on Turing (7.5).
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _set_seed(seed: int) -> None:
    clamped = int(seed) & 0xFFFFFFFF
    random.seed(clamped)
    np.random.seed(clamped)
    torch.manual_seed(clamped)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(clamped)


def _split_prompt_prefix(text: str) -> tuple[str, str]:
    """Split ``<prefix><|endofprompt|><body>`` into ``(prefix_with_marker, body)``."""
    idx = text.find(_END_OF_PROMPT)
    if idx == -1:
        return _DEFAULT_PROMPT_PREFIX, text
    split_at = idx + len(_END_OF_PROMPT)
    return text[:split_at], text[split_at:]


class CosyVoice3Pipeline:
    """Complete pure-inference CosyVoice 3.0 synthesis pipeline."""

    def __init__(
        self,
        *,
        config: CosyVoice3Config,
        device: torch.device,
        autocast_dtype: torch.dtype,
        tokenizer: CosyVoice3Tokenizer,
        text_frontend: CosyVoice3TextFrontend,
        onnx_frontend: CosyVoice3OnnxFrontend,
        llm: CosyVoice3LM,
        flow: CausalMaskedDiffWithDiT,
        hift: CausalHiFTGenerator,
        llm_variant: LLMVariant = "rl",
    ) -> None:
        self.cfg = config
        self.device = device
        self.autocast_dtype = autocast_dtype
        self.llm_variant = llm_variant
        self.tokenizer = tokenizer
        self.text_frontend = text_frontend
        self.onnx_frontend = onnx_frontend
        self.llm = llm
        self.flow = flow
        self.hift = hift

        self.token_hop_len = self.cfg.token_hop_len
        self.token_max_hop_len = 4 * self.token_hop_len
        self.stream_scale_factor = self.cfg.stream_scale_factor
        self.silent_tokens: frozenset[int] = frozenset(self.cfg.silent_tokens)
        self._llm_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None  # type: ignore[no-untyped-call]
        )

    @classmethod
    def from_pretrained(
        cls,
        model_dir: Path,
        *,
        device: torch.device,
        precision: PrecisionMode = "auto",
        llm_variant: LLMVariant = "rl",
        compile_mode: CompileMode = "none",
    ) -> CosyVoice3Pipeline:
        """Load Fun-CosyVoice3-0.5B-2512 weights cleanly without HyperPyYAML/Matcha-TTS."""
        config = CosyVoice3Config.from_model_dir(model_dir)
        autocast_dtype = resolve_autocast_dtype(device, precision)
        use_cuda = device.type == "cuda"
        cuda_device_id = int(device.index or 0) if use_cuda else 0

        blank_en_dir = model_dir / "CosyVoice-BlankEN"
        tokenizer = CosyVoice3Tokenizer(blank_en_dir, skip_special_tokens=True)
        text_frontend = CosyVoice3TextFrontend(tokenizer.encode)
        onnx_frontend = CosyVoice3OnnxFrontend(
            campplus_path=model_dir / "campplus.onnx",
            speech_tokenizer_path=model_dir / "speech_tokenizer_v3.onnx",
            use_cuda=use_cuda,
            cuda_device_id=cuda_device_id,
        )

        # 1. LLM (llm.rl.pt preferred when variant == "rl")
        llm_filename = "llm.rl.pt" if llm_variant == "rl" else "llm.pt"
        llm_ckpt_path = model_dir / llm_filename
        if not llm_ckpt_path.exists():
            raise FileNotFoundError(
                f"CosyVoice3 LLM checkpoint '{llm_filename}' not found in {model_dir}."
            )

        qwen_encoder = Qwen2Encoder(blank_en_dir)
        llm = CosyVoice3LM(
            qwen_encoder,
            config=config.llm,
            end_of_prompt_id=tokenizer.end_of_prompt_id,
        )
        llm_state = torch.load(llm_ckpt_path, map_location="cpu", weights_only=True)
        llm.load_state_dict(llm_state, strict=True)
        llm.to(device=device, dtype=autocast_dtype if use_cuda else torch.float32).eval()
        qwen_encoder.preserve_fp32_rotary()

        # 2. Flow Matching DiT (RotaryEmbedding._apply keeps inv_freq in float32)
        flow = CausalMaskedDiffWithDiT(config.flow)
        flow_state = torch.load(model_dir / "flow.pt", map_location="cpu", weights_only=True)
        flow.load_state_dict(flow_state, strict=True)
        flow.to(device=device, dtype=autocast_dtype if use_cuda else torch.float32).eval()

        # 3. Causal HiFT Vocoder (f0_predictor kept permanently in float64)
        hift = CausalHiFTGenerator(config.hift)
        hift_raw = torch.load(model_dir / "hift.pt", map_location="cpu", weights_only=True)
        hift.load_state_dict(normalize_hift_state_dict(hift_raw), strict=True)
        hift.prepare_for_inference(device)

        if compile_mode != "none" and use_cuda:
            # Always enable dynamic shapes and disable CUDA Graphs on variable-length DiT audio
            # sequences to avoid unbounded per-length CUDA Graph VRAM pools.
            resolved_mode = "default" if compile_mode == "reduce-overhead" else compile_mode
            if compile_mode == "reduce-overhead":
                logger.info(
                    "Using dynamic torch.compile(mode='default') for variable-length DiT "
                    "instead of static CUDA-graph reduce-overhead."
                )
            else:
                logger.info(
                    "Compiling CosyVoice 3.0 DiT estimator (mode=%s, dynamic=True).", resolved_mode
                )
            flow.decoder.estimator = torch.compile(  # type: ignore[assignment]
                flow.decoder.estimator, mode=resolved_mode, dynamic=True
            )

        logger.info(
            "Loaded CosyVoice 3.0 pipeline (variant=%s, device=%s, dtype=%s, compile=%s).",
            llm_variant,
            device,
            autocast_dtype,
            compile_mode,
        )
        return cls(
            config=config,
            device=device,
            autocast_dtype=autocast_dtype,
            tokenizer=tokenizer,
            text_frontend=text_frontend,
            onnx_frontend=onnx_frontend,
            llm=llm,
            flow=flow,
            hift=hift,
            llm_variant=llm_variant,
        )

    def extract_speaker_features(
        self,
        waveform_16k: torch.Tensor,
        waveform_24k: torch.Tensor,
        *,
        prompt_text: str | None = None,
    ) -> SpeakerFeatures:
        speech_token, speech_feat, embedding = self.onnx_frontend.extract_aligned_conditioning(
            waveform_16k, waveform_24k
        )
        return SpeakerFeatures(
            speech_token=speech_token,
            speech_feat=speech_feat,
            embedding=embedding,
            prompt_text=prompt_text,
        )

    def _autocast_ctx(self) -> Any:
        if self.device.type == "cuda" and self.autocast_dtype != torch.float32:
            return torch.amp.autocast("cuda", dtype=self.autocast_dtype)
        return nullcontext()

    def _encode_text_tensor(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        ids = self.tokenizer.encode(text)
        tensor = torch.tensor([ids], dtype=torch.int32, device=self.device)
        length = torch.tensor([tensor.shape[1]], dtype=torch.int32, device=self.device)
        return tensor, length

    def _normalize_prompt_with_prefix(self, prompt_text: str) -> str:
        prefix, body = _split_prompt_prefix(prompt_text)
        body = body.strip()
        if not body:
            return prefix
        normalized = self.text_frontend.normalize(body, split=False)
        resolved_body = normalized[0] if normalized else body
        return f"{prefix}{resolved_body}"

    def _token2wav(
        self,
        *,
        token: torch.Tensor,
        prompt_token: torch.Tensor,
        prompt_feat: torch.Tensor,
        embedding: torch.Tensor,
        token_offset: int,
        mel_cache: dict[str, Any],
        streaming: bool,
        finalize: bool,
        speed: float,
    ) -> torch.Tensor:
        with self._autocast_ctx():
            tts_mel = self.flow.inference(
                token=token.to(device=self.device, dtype=torch.int32),
                token_len=torch.tensor([token.shape[1]], dtype=torch.int32, device=self.device),
                prompt_token=prompt_token.to(device=self.device, dtype=torch.int32),
                prompt_token_len=torch.tensor(
                    [prompt_token.shape[1]], dtype=torch.int32, device=self.device
                ),
                prompt_feat=prompt_feat.to(device=self.device),
                embedding=embedding.to(device=self.device),
                streaming=streaming,
                finalize=finalize,
            )

        tts_mel = tts_mel[:, :, token_offset * self.flow.token_mel_ratio :]
        if "mel" in mel_cache:
            tts_mel = torch.cat([mel_cache["mel"], tts_mel], dim=2)
            mel_cache["mel"] = tts_mel
        else:
            mel_cache["mel"] = tts_mel
            mel_cache["speech_offset"] = 0

        if speed != 1.0:
            if token_offset != 0 or not finalize:
                logger.debug(
                    "Ignoring speed=%.2f during chunked streaming; applies to buffered mode.", speed
                )
            else:
                target_len = max(int(tts_mel.shape[2] / speed), 1)
                tts_mel = F.interpolate(tts_mel, size=target_len, mode="linear")

        tts_speech, _ = self.hift.inference(speech_feat=tts_mel, finalize=finalize)
        offset = int(mel_cache["speech_offset"])
        chunk = tts_speech[:, offset:]
        mel_cache["speech_offset"] = offset + chunk.shape[1]
        return chunk.detach().cpu().float()

    def _run_token_stream_to_wav(
        self,
        *,
        token_producer: Iterator[int],
        flow_prompt_token: torch.Tensor,
        prompt_feat: torch.Tensor,
        flow_embedding: torch.Tensor,
        stream: bool,
        speed: float,
        segment_stop: _StopSignal,
        filter_silent: bool = True,
    ) -> Iterator[torch.Tensor]:
        """Run LLM producer concurrently with Flow+HiFT consumer via Condition signaling."""
        cond = threading.Condition()
        tokens: list[int] = []
        done = False
        producer_error: list[BaseException] = []
        caller_stream = (
            torch.cuda.current_stream(self.device) if self._llm_stream is not None else None
        )

        def _produce() -> None:
            nonlocal done
            silent_streak = 0
            max_silent = 5
            if self._llm_stream is not None and caller_stream is not None:
                self._llm_stream.wait_stream(caller_stream)
            stream_ctx = (
                torch.cuda.stream(self._llm_stream)
                if self._llm_stream is not None
                else nullcontext()
            )
            try:
                with stream_ctx, self._autocast_ctx():
                    for tok in token_producer:
                        if segment_stop.is_set():
                            break
                        if filter_silent and tok in self.silent_tokens:
                            silent_streak += 1
                            if silent_streak > max_silent:
                                continue
                        else:
                            silent_streak = 0
                        with cond:
                            tokens.append(int(tok))
                            cond.notify()
            except BaseException as exc:
                producer_error.append(exc)
            finally:
                if self._llm_stream is not None:
                    self._llm_stream.synchronize()
                with cond:
                    done = True
                    cond.notify_all()

        thread = threading.Thread(target=_produce, name="cosyvoice3-llm", daemon=True)
        thread.start()
        mel_cache: dict[str, Any] = {}

        try:
            if stream:
                token_offset = 0
                hop_len = self.token_hop_len
                prompt_len = int(flow_prompt_token.shape[1])
                prompt_pad = (
                    int(math.ceil(prompt_len / hop_len) * hop_len - prompt_len)
                    if prompt_len > 0
                    else 0
                )

                while True:
                    this_hop = hop_len + prompt_pad if token_offset == 0 else hop_len
                    needed = token_offset + this_hop + self.flow.pre_lookahead_len

                    with cond:
                        while len(tokens) < needed and not done:
                            if segment_stop.is_set():
                                break
                            cond.wait(timeout=0.5)

                        if producer_error:
                            raise producer_error[0]
                        if segment_stop.is_set():
                            return
                        available = len(tokens)
                        if available >= needed:
                            slice_tokens = tokens[:needed]
                        elif done:
                            break
                        else:
                            continue

                    chunk_tensor = torch.tensor(slice_tokens, dtype=torch.int32).unsqueeze(0)
                    wav = self._token2wav(
                        token=chunk_tensor,
                        prompt_token=flow_prompt_token,
                        prompt_feat=prompt_feat,
                        embedding=flow_embedding,
                        token_offset=token_offset,
                        mel_cache=mel_cache,
                        streaming=True,
                        finalize=False,
                        speed=1.0,
                    )
                    token_offset += this_hop
                    hop_len = min(self.token_max_hop_len, int(hop_len * self.stream_scale_factor))
                    if wav.numel() > 0:
                        yield wav

                thread.join()
                if producer_error:
                    raise producer_error[0]
                if segment_stop.is_set():
                    return
                if tokens:
                    final_tensor = torch.tensor(tokens, dtype=torch.int32).unsqueeze(0)
                    wav = self._token2wav(
                        token=final_tensor,
                        prompt_token=flow_prompt_token,
                        prompt_feat=prompt_feat,
                        embedding=flow_embedding,
                        token_offset=token_offset,
                        mel_cache=mel_cache,
                        streaming=True,
                        finalize=True,
                        speed=1.0,
                    )
                    if wav.numel() > 0:
                        yield wav
            else:
                thread.join()
                if producer_error:
                    raise producer_error[0]
                if segment_stop.is_set():
                    return
                if not tokens:
                    return
                all_tokens = torch.tensor(tokens, dtype=torch.int32).unsqueeze(0)
                wav = self._token2wav(
                    token=all_tokens,
                    prompt_token=flow_prompt_token,
                    prompt_feat=prompt_feat,
                    embedding=flow_embedding,
                    token_offset=0,
                    mel_cache=mel_cache,
                    streaming=False,
                    finalize=True,
                    speed=speed,
                )
                if wav.numel() > 0:
                    yield wav
        finally:
            # Only signal local segment shutdown; never mutate the caller's stop_event.
            segment_stop.cancel_local()
            with cond:
                cond.notify_all()
            thread.join(timeout=5.0)

    def synthesize_zero_shot(
        self,
        text: str,
        *,
        prompt_text: str,
        speaker: SpeakerFeatures,
        stream: bool = False,
        speed: float = 1.0,
        seed: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> Iterator[torch.Tensor]:
        if seed is not None:
            _set_seed(seed)
        norm_prompt = self._normalize_prompt_with_prefix(prompt_text)
        prompt_tok, prompt_tok_len = self._encode_text_tensor(norm_prompt)

        for segment in self.text_frontend.normalize(text, split=True):
            if stop_event is not None and stop_event.is_set():
                return
            seg_stop = _StopSignal(stop_event)
            seg_tok, seg_tok_len = self._encode_text_tensor(segment)
            llm_tokens = self.llm.inference(
                text=seg_tok,
                text_len=seg_tok_len,
                prompt_text=prompt_tok,
                prompt_text_len=prompt_tok_len,
                prompt_speech_token=speaker.speech_token.to(self.device),
                prompt_speech_token_len=torch.tensor(
                    [speaker.speech_token.shape[1]], dtype=torch.int32, device=self.device
                ),
                stop_event=seg_stop,
            )
            yield from self._run_token_stream_to_wav(
                token_producer=llm_tokens,
                flow_prompt_token=speaker.speech_token,
                prompt_feat=speaker.speech_feat,
                flow_embedding=speaker.embedding,
                stream=stream,
                speed=speed,
                segment_stop=seg_stop,
            )

    def synthesize_cross_lingual(
        self,
        text: str,
        *,
        speaker: SpeakerFeatures,
        stream: bool = False,
        speed: float = 1.0,
        seed: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> Iterator[torch.Tensor]:
        if seed is not None:
            _set_seed(seed)
        prefix, body = _split_prompt_prefix(text)
        prefix_tok, prefix_len = self._encode_text_tensor(prefix)
        empty_speech = torch.zeros((1, 0), dtype=torch.int32, device=self.device)
        empty_len = torch.zeros((1,), dtype=torch.int32, device=self.device)

        for segment in self.text_frontend.normalize(body, split=True):
            if stop_event is not None and stop_event.is_set():
                return
            seg_stop = _StopSignal(stop_event)
            seg_tok, seg_tok_len = self._encode_text_tensor(segment)
            llm_tokens = self.llm.inference(
                text=seg_tok,
                text_len=seg_tok_len,
                prompt_text=prefix_tok,
                prompt_text_len=prefix_len,
                prompt_speech_token=empty_speech,
                prompt_speech_token_len=empty_len,
                stop_event=seg_stop,
            )
            yield from self._run_token_stream_to_wav(
                token_producer=llm_tokens,
                flow_prompt_token=speaker.speech_token,
                prompt_feat=speaker.speech_feat,
                flow_embedding=speaker.embedding,
                stream=stream,
                speed=speed,
                segment_stop=seg_stop,
            )

    def synthesize_instruct(
        self,
        text: str,
        *,
        instruct_text: str,
        speaker: SpeakerFeatures,
        stream: bool = False,
        speed: float = 1.0,
        seed: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> Iterator[torch.Tensor]:
        if seed is not None:
            _set_seed(seed)
        instruct_tok, instruct_tok_len = self._encode_text_tensor(instruct_text)
        empty_speech = torch.zeros((1, 0), dtype=torch.int32, device=self.device)
        empty_len = torch.zeros((1,), dtype=torch.int32, device=self.device)

        for segment in self.text_frontend.normalize(text, split=True):
            if stop_event is not None and stop_event.is_set():
                return
            seg_stop = _StopSignal(stop_event)
            seg_tok, seg_tok_len = self._encode_text_tensor(segment)
            llm_tokens = self.llm.inference(
                text=seg_tok,
                text_len=seg_tok_len,
                prompt_text=instruct_tok,
                prompt_text_len=instruct_tok_len,
                prompt_speech_token=empty_speech,
                prompt_speech_token_len=empty_len,
                stop_event=seg_stop,
            )
            yield from self._run_token_stream_to_wav(
                token_producer=llm_tokens,
                flow_prompt_token=speaker.speech_token,
                prompt_feat=speaker.speech_feat,
                flow_embedding=speaker.embedding,
                stream=stream,
                speed=speed,
                segment_stop=seg_stop,
            )

    def synthesize_voice_conversion(
        self,
        source_waveform_16k: torch.Tensor,
        *,
        speaker: SpeakerFeatures,
        stream: bool = False,
        speed: float = 1.0,
        stop_event: threading.Event | None = None,
    ) -> Iterator[torch.Tensor]:
        source_tokens = self.onnx_frontend.extract_speech_token(source_waveform_16k)
        token_list = [int(t) for t in source_tokens.flatten().tolist()]
        seg_stop = _StopSignal(stop_event)
        yield from self._run_token_stream_to_wav(
            token_producer=iter(token_list),
            flow_prompt_token=speaker.speech_token,
            prompt_feat=speaker.speech_feat,
            flow_embedding=speaker.embedding,
            stream=stream,
            speed=speed,
            segment_stop=seg_stop,
            filter_silent=False,
        )

    def synthesize_bistream(
        self,
        text_chunks: Iterator[str],
        *,
        prompt_text: str,
        speaker: SpeakerFeatures,
        speed: float = 1.0,
        seed: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> Iterator[torch.Tensor]:
        """True bidirectional streaming: text chunks in -> streaming 24 kHz audio out."""
        if seed is not None:
            _set_seed(seed)

        seg_stop = _StopSignal(stop_event)
        prompt_tok, _ = self._encode_text_tensor(prompt_text)
        prompt_ids = prompt_tok.flatten().tolist()
        has_reference_transcript = (
            self.tokenizer.end_of_prompt_id in prompt_ids
            and prompt_ids.index(self.tokenizer.end_of_prompt_id) < len(prompt_ids) - 1
        )
        # Only feed reference speech tokens to LLM bistream when a reference transcript is paired
        # after <|endofprompt|>; otherwise Flow alone provides speaker timbre.
        llm_prompt_speech = (
            speaker.speech_token.to(self.device)
            if has_reference_transcript
            else torch.zeros((1, 0), dtype=torch.int32, device=self.device)
        )

        def _text_token_iter() -> Iterator[torch.Tensor]:
            for raw_chunk in text_chunks:
                if seg_stop.is_set():
                    return
                if not raw_chunk:
                    continue
                ids = self.tokenizer.encode(raw_chunk)
                if ids:
                    yield torch.tensor([ids], dtype=torch.int32, device=self.device)

        llm_tokens = self.llm.inference_bistream(
            text_tokens_iter=_text_token_iter(),
            prompt_text=prompt_tok,
            prompt_speech_token=llm_prompt_speech,
            stop_event=seg_stop,
        )
        yield from self._run_token_stream_to_wav(
            token_producer=llm_tokens,
            flow_prompt_token=speaker.speech_token,
            prompt_feat=speaker.speech_feat,
            flow_embedding=speaker.embedding,
            stream=True,
            speed=speed,
            segment_stop=seg_stop,
        )
