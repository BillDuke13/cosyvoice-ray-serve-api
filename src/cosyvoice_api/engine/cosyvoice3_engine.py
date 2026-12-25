"""CosyVoice 3.0 implementation of the pluggable TTSEngine protocol."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterator
from typing import Any

import numpy as np
import ray
import torch

from cosyvoice_api.audio.decoder import decode_audio_bytes
from cosyvoice_api.audio.encoder import normalize_audio_array, validate_audio_tensor
from cosyvoice_api.config import Settings
from cosyvoice_api.engine.cache import SpeakerConditioningCache
from cosyvoice_api.engine.hub import ensure_model_downloaded
from cosyvoice_api.engine.protocol import (
    AudioChunk,
    EngineInfo,
    ReferenceAudioPayload,
    SynthesisMode,
    SynthesisRequest,
)
from cosyvoice_api.models.cosyvoice3.pipeline import CosyVoice3Pipeline, SpeakerFeatures

logger = logging.getLogger(__name__)


def configure_cuda_environment() -> None:
    """Apply safe CUDA environment defaults without overriding explicit user settings."""
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def configure_torch_cuda() -> None:
    """Enable TF32 and cuDNN autotuning when CUDA is available."""
    if not torch.cuda.is_available():
        logger.info("CUDA unavailable; running inference on CPU.")
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.enabled = True
    # Disable cuDNN exhaustive benchmarking on variable-length speech Conv1d tensors to avoid
    # first-hit latency spikes and inconsistent causal chunk kernels.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False

    logger.info("PyTorch %s | CUDA devices: %d", torch.__version__, torch.cuda.device_count())
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        logger.info("CUDA device %d: %s (%.1f GB)", idx, props.name, props.total_memory / 1024**3)


def resolve_local_cuda_ordinal(assigned_gpu_id: Any, device_count: int) -> int:
    """Map a Ray-assigned physical GPU ID or UUID to this actor's local CUDA ordinal."""
    if device_count <= 1:
        return 0

    assigned_str = str(assigned_gpu_id).strip()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible:
        visible_ids = [item.strip() for item in visible.split(",") if item.strip()]
        if assigned_str in visible_ids:
            idx = visible_ids.index(assigned_str)
            if idx < device_count:
                return idx

    try:
        numeric_id = int(assigned_str)
    except ValueError:
        return 0
    return numeric_id if 0 <= numeric_id < device_count else 0


class CosyVoice3Engine:
    """TTSEngine implementation wrapping the pure-inference CosyVoice3Pipeline."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._device_str: str = "cpu"
        self._precision_str: str = "float32"
        self._pipeline: CosyVoice3Pipeline | None = None
        self._speaker_cache = SpeakerConditioningCache(maxsize=settings.model.speaker_cache_size)

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def device(self) -> str:
        return self._device_str

    @property
    def sample_rate(self) -> int:
        if self._pipeline is not None:
            return self._pipeline.cfg.sample_rate
        return self.settings.audio.sample_rate

    def select_device(self) -> str:
        if self.settings.worker.num_gpus <= 0 or not torch.cuda.is_available():
            return "cpu"

        try:
            gpu_ids = ray.get_gpu_ids() if ray.is_initialized() else [0]
            if not gpu_ids:
                logger.warning(
                    "CUDA is available, but Ray assigned no GPU to this replica; using CPU."
                )
                return "cpu"

            device_count = torch.cuda.device_count()
            ordinal = resolve_local_cuda_ordinal(gpu_ids[0], device_count)
            device_str = f"cuda:{ordinal}"
            _ = torch.tensor([1.0], device=device_str)
            return device_str
        except Exception as exc:
            logger.error("GPU setup failed (%s); falling back to CPU.", exc)
            return "cpu"

    def load(self) -> None:
        """Download weights if missing, initialize CosyVoice 3.0 pipeline, and warm device."""
        configure_cuda_environment()
        configure_torch_cuda()
        self.settings.ensure_runtime_dirs(include_models=True, include_voices=False)
        self._device_str = self.select_device()

        local_dir = ensure_model_downloaded(self.settings.model_dir, self.settings.model)
        device = torch.device(self._device_str)

        try:
            pipeline = CosyVoice3Pipeline.from_pretrained(
                local_dir,
                device=device,
                precision=self.settings.model.precision,
                llm_variant=self.settings.model.llm_variant,
                compile_mode=self.settings.model.compile_mode,
            )
        except Exception as exc:
            if device.type == "cuda" and self.settings.model.precision != "fp32":
                logger.warning(
                    "Pipeline init failed with precision=%s (%s); retrying with fp32.",
                    self.settings.model.precision,
                    exc,
                )
                pipeline = CosyVoice3Pipeline.from_pretrained(
                    local_dir,
                    device=device,
                    precision="fp32",
                    llm_variant=self.settings.model.llm_variant,
                    compile_mode="none",
                )
            else:
                raise RuntimeError(f"Failed to load CosyVoice 3.0 model: {exc}") from exc

        self._pipeline = pipeline
        self._precision_str = str(pipeline.autocast_dtype).removeprefix("torch.")

    def close(self) -> None:
        if self._pipeline is not None:
            self._pipeline = None
            logger.info("Released CosyVoice 3.0 pipeline.")
        self._speaker_cache.clear()
        if self._device_str.startswith("cuda") and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception as exc:
                logger.warning("Failed to clear CUDA cache on %s: %s", self._device_str, exc)

    def resize_speaker_cache(self, maxsize: int) -> None:
        self._speaker_cache.resize(maxsize)

    def evict_voice_cache(self, voice_id: str) -> int:
        return self._speaker_cache.evict_voice(voice_id)

    def info(self) -> EngineInfo:
        stats = self._speaker_cache.stats()
        return EngineInfo(
            engine_name="cosyvoice3-native",
            model_family="cosyvoice3",
            model_id=self.settings.model.model_id,
            model_variant=self.settings.model.llm_variant,
            model_dir=str(self.settings.model_dir),
            device=self._device_str,
            precision=self._precision_str,
            sample_rate=self.sample_rate,
            loaded=self.is_loaded,
            speaker_cache_entries=stats.entries,
            speaker_cache_maxsize=stats.maxsize,
            speaker_cache_hits=stats.hits,
            speaker_cache_misses=stats.misses,
            extra={
                "checkpoint_filename": self.settings.model.checkpoint_filename,
                "model_source": self.settings.model.model_source,
                "compile_mode": self.settings.model.compile_mode,
            },
        )

    def _require_pipeline(self) -> CosyVoice3Pipeline:
        if self._pipeline is None:
            raise RuntimeError("CosyVoice 3.0 model is not loaded.")
        return self._pipeline

    def _resolve_speaker(
        self,
        pipeline: CosyVoice3Pipeline,
        reference: ReferenceAudioPayload | None,
    ) -> tuple[SpeakerFeatures, bool]:
        if reference is None:
            raise ValueError("Reference audio payload is required for CosyVoice 3.0 synthesis.")

        def _compute() -> SpeakerFeatures:
            wav_16k, wav_24k = decode_audio_bytes(
                reference.raw_bytes,
                max_duration_s=self.settings.audio.max_reference_duration_s,
                target_sample_rates=(
                    self.settings.audio.reference_sample_rate,
                    self.settings.audio.sample_rate,
                ),
            )
            return pipeline.extract_speaker_features(
                torch.from_numpy(wav_16k).unsqueeze(0),
                torch.from_numpy(wav_24k).unsqueeze(0),
                prompt_text=reference.prompt_text,
            )

        return self._speaker_cache.get_or_compute(
            voice_id=reference.voice_id,
            content_sha256=reference.content_sha256,
            compute=_compute,
        )

    def _yield_validated_chunks(
        self,
        raw_chunks: Iterator[torch.Tensor],
        *,
        sample_rate: int,
    ) -> Iterator[AudioChunk]:
        emitted = 0
        for idx, tensor in enumerate(raw_chunks):
            if not validate_audio_tensor(tensor):
                logger.warning("Skipping invalid audio tensor chunk %d.", idx)
                continue
            arr = tensor.detach().cpu().float().numpy()
            if arr.ndim > 1:
                arr = arr.reshape(-1)
            # Preserve continuous causal chunk gain without per-chunk peak boosting.
            clipped = np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)
            yield AudioChunk(
                samples=clipped,
                sample_rate=sample_rate,
                chunk_index=emitted,
                is_final=False,
            )
            emitted += 1
        if emitted == 0:
            raise RuntimeError("TTS synthesis produced no valid audio chunks.")

    def stream_synthesize(
        self,
        request: SynthesisRequest,
        *,
        stop_event: threading.Event | None = None,
    ) -> Iterator[AudioChunk]:
        pipeline = self._require_pipeline()
        speaker, _hit = self._resolve_speaker(pipeline, request.reference)

        if request.mode == SynthesisMode.ZERO_SHOT:
            if not request.prompt_text:
                raise ValueError("Zero-shot synthesis requires 'prompt_text'.")
            raw_iter = pipeline.synthesize_zero_shot(
                request.text,
                prompt_text=request.prompt_text,
                speaker=speaker,
                stream=request.stream,
                speed=request.speed,
                seed=request.seed,
                stop_event=stop_event,
            )
        elif request.mode == SynthesisMode.CROSS_LINGUAL:
            raw_iter = pipeline.synthesize_cross_lingual(
                request.text,
                speaker=speaker,
                stream=request.stream,
                speed=request.speed,
                seed=request.seed,
                stop_event=stop_event,
            )
        elif request.mode == SynthesisMode.INSTRUCT:
            if not request.instruction:
                raise ValueError("Instruct synthesis requires 'instruction'.")
            raw_iter = pipeline.synthesize_instruct(
                request.text,
                instruct_text=request.instruction,
                speaker=speaker,
                stream=request.stream,
                speed=request.speed,
                seed=request.seed,
                stop_event=stop_event,
            )
        elif request.mode == SynthesisMode.VOICE_CONVERSION:
            if not request.source_audio_bytes:
                raise ValueError("Voice conversion requires 'source_audio_bytes'.")
            (src_16k,) = decode_audio_bytes(
                request.source_audio_bytes,
                max_duration_s=self.settings.audio.max_reference_duration_s,
                target_sample_rates=(self.settings.audio.reference_sample_rate,),
            )
            raw_iter = pipeline.synthesize_voice_conversion(
                torch.from_numpy(src_16k).unsqueeze(0),
                speaker=speaker,
                stream=request.stream,
                speed=request.speed,
                stop_event=stop_event,
            )
        else:
            raise ValueError(f"Unsupported synthesis mode for stream_synthesize: {request.mode}")

        if request.stream:
            yield from self._yield_validated_chunks(raw_iter, sample_rate=pipeline.cfg.sample_rate)
            return

        # Buffered mode: concatenate all segments first, then apply safe peak limiting once.
        parts: list[np.ndarray] = [
            chunk.samples
            for chunk in self._yield_validated_chunks(
                raw_iter, sample_rate=pipeline.cfg.sample_rate
            )
        ]
        combined = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        combined = normalize_audio_array(combined)
        yield AudioChunk(
            samples=combined,
            sample_rate=pipeline.cfg.sample_rate,
            chunk_index=0,
            is_final=True,
        )

    def stream_bistream(
        self,
        request: SynthesisRequest,
        text_chunks: Iterator[str],
        *,
        stop_event: threading.Event | None = None,
    ) -> Iterator[AudioChunk]:
        pipeline = self._require_pipeline()
        speaker, _hit = self._resolve_speaker(pipeline, request.reference)
        prompt_text = request.prompt_text or request.instruction
        if not prompt_text:
            raise ValueError("Bi-streaming synthesis requires a formatted prompt_text/instruction.")
        raw_iter = pipeline.synthesize_bistream(
            text_chunks,
            prompt_text=prompt_text,
            speaker=speaker,
            speed=request.speed,
            seed=request.seed,
            stop_event=stop_event,
        )
        yield from self._yield_validated_chunks(raw_iter, sample_rate=pipeline.cfg.sample_rate)
