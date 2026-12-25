"""Numerical and functional tests for pure-PyTorch feature extractors and text frontend."""

from __future__ import annotations

import math

import pytest
import torch

from cosyvoice_api.models.cosyvoice3.features import (
    extract_flow_mel,
    extract_kaldi_fbank,
    extract_whisper_log_mel,
)
from cosyvoice_api.models.cosyvoice3.text_frontend import (
    CosyVoice3TextFrontend,
    contains_chinese,
    is_only_punctuation,
    replace_blank_between_cjk,
    spell_out_numbers,
    split_paragraph,
)


def _tone(sr: int, freq_hz: float, duration_s: float = 1.0) -> torch.Tensor:
    t = torch.arange(int(sr * duration_s), dtype=torch.float32) / float(sr)
    return 0.5 * torch.sin(2.0 * math.pi * freq_hz * t)


def test_whisper_128_mel_shape_range_and_finiteness() -> None:
    wav_16k = _tone(16000, 440.0, duration_s=1.0)
    mel = extract_whisper_log_mel(wav_16k)
    assert mel.shape == (1, 128, 100)
    assert mel.dtype == torch.float32
    assert torch.isfinite(mel).all()
    # Whisper dynamic range clamping caps spread at 8.0 / 4.0 = 2.0
    assert float(mel.max() - mel.min()) <= 2.0 + 1e-4


def test_flow_80_mel_shape_and_alignment() -> None:
    wav_24k = _tone(24000, 440.0, duration_s=1.0)
    mel = extract_flow_mel(wav_24k)
    # hop_size=480 at 24 kHz => 50 frames per second
    assert mel.shape == (1, 80, 50)
    assert mel.dtype == torch.float32
    assert torch.isfinite(mel).all()
    # 440 Hz tone should have higher energy in lower mel bins than highest mel bins
    assert float(mel[0, 5:20].mean()) > float(mel[0, 65:80].mean())


def test_kaldi_80_fbank_shape_frequency_selectivity_and_validation() -> None:
    wav_low = _tone(16000, 400.0, duration_s=1.0)
    wav_high = _tone(16000, 4000.0, duration_s=1.0)

    fbank_low = extract_kaldi_fbank(wav_low)
    fbank_high = extract_kaldi_fbank(wav_high)

    # snip_edges=True: 1 + (16000 - 400) // 160 = 98 frames
    assert fbank_low.shape == (98, 80)
    assert fbank_high.shape == (98, 80)
    assert torch.isfinite(fbank_low).all()
    assert torch.isfinite(fbank_high).all()

    peak_bin_low = int(fbank_low.mean(dim=0).argmax().item())
    peak_bin_high = int(fbank_high.mean(dim=0).argmax().item())
    assert peak_bin_low < peak_bin_high

    with pytest.raises(ValueError, match="too short"):
        extract_kaldi_fbank(torch.zeros(100))


def test_text_frontend_helpers_and_ssml_passthrough() -> None:
    assert contains_chinese("你好世界") is True
    assert contains_chinese("Hello world") is False
    # Leading/trailing spaces must never raise IndexError (regression vs upstream)
    assert replace_blank_between_cjk(" 你好 world hello 啊 ") == "你好world hello啊"
    assert is_only_punctuation("...！？") is True
    assert is_only_punctuation("hello!") is False

    frontend = CosyVoice3TextFrontend(encode_fn=lambda s: list(s.encode("utf-8")))
    assert spell_out_numbers("I have 3 cats", frontend._inflect) == "I have three cats"
    # Unicode superscripts and 100-digit sequences must never crash or corrupt text
    assert "²" in spell_out_numbers("Area is 10m²", frontend._inflect)
    huge_digits = spell_out_numbers("9" * 80, frontend._inflect)
    assert "nine" in huge_digits

    # English WeText must NOT emit Chinese for digit-only English input
    en_norm = frontend.normalize("123", split=True)
    assert en_norm
    assert not contains_chinese(en_norm[0])

    # Prompt markers must pass through untouched
    prompt = "You are a helpful assistant.<|endofprompt|>Hello 123"
    assert frontend.normalize(prompt, split=True) == [prompt]

    chunks = split_paragraph(
        "第一句话很长需要分段。第二句话紧接着出现！",
        tokenize=lambda s: [0] * len(s),
        lang="zh",
        token_max_n=12,
        token_min_n=5,
        merge_len=3,
    )
    assert len(chunks) == 2

    # Punctuation-free long English text must still split cleanly under token_max_n
    long_en = " ".join(["word"] * 120)
    en_chunks = split_paragraph(
        long_en,
        tokenize=lambda s: [0] * len(s.split()),
        lang="en",
        token_max_n=30,
        token_min_n=15,
        merge_len=5,
    )
    assert len(en_chunks) >= 3


def test_text_frontend_preserves_bracketed_phoneme_tags() -> None:
    frontend = CosyVoice3TextFrontend(encode_fn=lambda s: list(s.encode("utf-8")))

    # Direct spell_out_numbers must never expand digits inside [...] tags
    assert spell_out_numbers("Hello [AY1] world 2", frontend._inflect) == "Hello [AY1] world two"

    # Full English normalization preserves [AY1] while normalizing surrounding numbers
    en_out = frontend.normalize("Hello [AY1] world 2", split=False)
    assert len(en_out) == 1
    assert "[AY1]" in en_out[0]
    assert "two" in en_out[0].lower()

    # Full Chinese normalization preserves [AY1] while normalizing surrounding numbers
    zh_out = frontend.normalize("你好 [AY1] 世界 2", split=False)
    assert len(zh_out) == 1
    assert "[AY1]" in zh_out[0]
    assert "二" in zh_out[0]

    # Literal sentinel prefix in user text must never collide with bracket masking
    collision_out = frontend.normalize("CVPHONEME [UW2] 3", split=False)
    assert len(collision_out) == 1
    assert "CVPHONEME" in collision_out[0]
    assert "[UW2]" in collision_out[0]
