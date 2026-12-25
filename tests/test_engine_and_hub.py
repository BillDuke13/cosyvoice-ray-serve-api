"""Tests for dual-hub downloader, LRU speaker conditioning cache, and CosyVoice3Engine."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from cosyvoice_api.config import ModelSettings
from cosyvoice_api.engine.cache import SpeakerConditioningCache
from cosyvoice_api.engine.cosyvoice3_engine import (
    CosyVoice3Engine,
    configure_cuda_environment,
    resolve_local_cuda_ordinal,
)
from cosyvoice_api.engine.hub import (
    ensure_model_downloaded,
    model_files_present,
    required_model_files,
)
from cosyvoice_api.engine.protocol import (
    ReferenceAudioPayload,
    SynthesisMode,
    SynthesisRequest,
)
from cosyvoice_api.models.cosyvoice3.pipeline import SpeakerFeatures
from tests.conftest import make_test_settings, make_wav_bytes


def _populate_model_dir(model_dir: Path, *, llm_variant: str = "rl") -> None:
    for rel in required_model_files(llm_variant):
        path = model_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stub")


def test_dual_hub_downloader_rl_variant_and_hf_to_modelscope_fallback(tmp_path: Path) -> None:
    model_dir = tmp_path / "Fun-CosyVoice3-0.5B"
    assert model_files_present(model_dir, llm_variant="rl") is False

    settings = ModelSettings(model_source="auto", llm_variant="rl")

    def fake_ms_download(
        _model_id: str,
        local_dir: str,
        revision: str,
        *,
        allow_patterns: list[str] | None = None,
    ) -> None:
        assert revision == "master"
        assert allow_patterns is not None
        assert "CosyVoice-BlankEN/vocab.json" in allow_patterns
        assert "CosyVoice-BlankEN/merges.txt" in allow_patterns
        assert "CosyVoice-BlankEN/model.safetensors" not in allow_patterns
        _populate_model_dir(Path(local_dir), llm_variant="rl")

    with (
        patch(
            "cosyvoice_api.engine.hub._download_from_huggingface",
            side_effect=RuntimeError("HF unreachable"),
        ) as hf_mock,
        patch(
            "cosyvoice_api.engine.hub._download_from_modelscope",
            side_effect=fake_ms_download,
        ) as ms_mock,
    ):
        resolved = ensure_model_downloaded(model_dir, settings)

    assert resolved == model_dir
    assert hf_mock.call_count == 1
    assert ms_mock.call_count == 1
    assert model_files_present(model_dir, llm_variant="rl") is True
    # RL checkpoint was downloaded; base llm.pt was not created
    assert model_files_present(model_dir, llm_variant="base") is False


def test_speaker_conditioning_cache_lru_and_eviction() -> None:
    cache = SpeakerConditioningCache(maxsize=2)
    calls = 0

    def make_feat(val: float) -> SpeakerFeatures:
        nonlocal calls
        calls += 1
        return SpeakerFeatures(
            speech_token=torch.zeros((1, 2), dtype=torch.int32),
            speech_feat=torch.zeros((1, 4, 80)),
            embedding=torch.full((1, 192), val),
        )

    f1, hit1 = cache.get_or_compute(
        voice_id="v1", content_sha256="h1", compute=lambda: make_feat(1.0)
    )
    f1_again, hit2 = cache.get_or_compute(
        voice_id="v1", content_sha256="h1", compute=lambda: make_feat(9.0)
    )
    assert hit1 is False
    assert hit2 is True
    assert f1_again is f1
    assert calls == 1

    cache.get_or_compute(voice_id="v2", content_sha256="h2", compute=lambda: make_feat(2.0))
    # Touch v1 so v2 becomes LRU, then insert v3 -> evicts v2
    cache.get_or_compute(voice_id="v1", content_sha256="h1", compute=lambda: make_feat(9.0))
    cache.get_or_compute(voice_id="v3", content_sha256="h3", compute=lambda: make_feat(3.0))

    stats = cache.stats()
    assert stats.entries == 2
    assert stats.hits == 2
    assert stats.misses == 3

    assert cache.evict_voice("v1") == 1
    assert cache.stats().entries == 1


def test_cuda_ordinal_mapping_and_env_defaults() -> None:
    assert resolve_local_cuda_ordinal(1, device_count=1) == 0
    assert resolve_local_cuda_ordinal("GPU-uuid", device_count=1) == 0

    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-a,GPU-b"}):
        assert resolve_local_cuda_ordinal("GPU-b", device_count=2) == 1
        assert resolve_local_cuda_ordinal("GPU-a", device_count=2) == 0

    with patch.dict(os.environ, {"CUDA_LAUNCH_BLOCKING": "1"}, clear=True):
        configure_cuda_environment()
        assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        assert os.environ["CUDA_LAUNCH_BLOCKING"] == "1"
        assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"


def test_cosyvoice3_engine_uses_speaker_cache_across_requests(tmp_path: Path) -> None:
    settings = make_test_settings(tmp_path)
    engine = CosyVoice3Engine(settings)

    fake_pipeline = MagicMock()
    fake_pipeline.cfg.sample_rate = 24000
    fake_pipeline.autocast_dtype = torch.float32
    fake_pipeline.extract_speaker_features.return_value = SpeakerFeatures(
        speech_token=torch.zeros((1, 4), dtype=torch.int32),
        speech_feat=torch.zeros((1, 8, 80)),
        embedding=torch.zeros((1, 192)),
    )
    fake_pipeline.synthesize_cross_lingual.return_value = iter([torch.tensor([[0.25, -0.5, 0.1]])])
    engine._pipeline = fake_pipeline

    ref = ReferenceAudioPayload(
        raw_bytes=make_wav_bytes(duration_s=0.3),
        content_sha256="abc123",
        voice_id="qwen",
    )
    req = SynthesisRequest(
        mode=SynthesisMode.CROSS_LINGUAL,
        text="You are a helpful assistant.<|endofprompt|>Hello",
        reference=ref,
        stream=False,
    )

    chunks1 = list(engine.stream_synthesize(req))
    assert len(chunks1) == 1
    assert fake_pipeline.extract_speaker_features.call_count == 1

    fake_pipeline.synthesize_cross_lingual.return_value = iter([torch.tensor([[0.25, -0.5, 0.1]])])
    chunks2 = list(engine.stream_synthesize(req))
    assert len(chunks2) == 1
    # Second request hit LRU cache instead of recomputing ONNX/Mel/Fbank features
    assert fake_pipeline.extract_speaker_features.call_count == 1
    info = engine.info()
    assert info.speaker_cache_hits == 1
    assert info.speaker_cache_misses == 1
