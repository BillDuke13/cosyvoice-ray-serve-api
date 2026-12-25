"""Tests for CosyVoice 3.0 models, Transformers 5.x KV-cache parity, and streaming pipeline."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
import torch
from transformers import Qwen2Config

from cosyvoice_api.models.cosyvoice3.config import (
    CosyVoice3Config,
    FlowConfig,
    HiFTConfig,
    LLMConfig,
)
from cosyvoice_api.models.cosyvoice3.dit import DiT
from cosyvoice_api.models.cosyvoice3.flow import CausalMaskedDiffWithDiT
from cosyvoice_api.models.cosyvoice3.hift import CausalHiFTGenerator, normalize_hift_state_dict
from cosyvoice_api.models.cosyvoice3.llm import CosyVoice3LM, Qwen2Encoder
from cosyvoice_api.models.cosyvoice3.pipeline import CosyVoice3Pipeline, SpeakerFeatures
from cosyvoice_api.models.cosyvoice3.sampling import (
    nucleus_sampling,
    ras_sampling,
    sample_speech_token,
)


def _tiny_qwen_config() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )


def test_qwen2_encoder_transformers_v5_kv_cache_matches_full_forward() -> None:
    """Regression test for FunAudioLLM/CosyVoice #1953 under transformers >= 4.53 / 5.x.

    Verifies incremental DynamicCache decoding matches a single full-sequence forward
    AND matches Qwen2ForCausalLM(..., output_hidden_states=True).hidden_states[-1].
    """
    torch.manual_seed(42)
    encoder = Qwen2Encoder(config=_tiny_qwen_config()).eval()

    seq = torch.randn(1, 12, 32)
    full_mask = torch.ones((1, 12), dtype=torch.bool)
    with torch.inference_mode():
        ref_out = encoder.model(
            inputs_embeds=seq,
            attention_mask=full_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        ref_hidden = ref_out.hidden_states[-1]

    # Prefill 5 tokens, then decode 7 steps one token at a time using DynamicCache
    prefill, cache = encoder.forward_one_step(seq[:, :5, :], cache=None)
    assert torch.allclose(prefill, ref_hidden[:, :5, :], atol=1e-5, rtol=1e-5)

    step_outputs = [prefill]
    for pos in range(5, 12):
        step_hidden, cache = encoder.forward_one_step(seq[:, pos : pos + 1, :], cache=cache)
        step_outputs.append(step_hidden)

    reconstructed = torch.cat(step_outputs, dim=1)
    assert torch.allclose(reconstructed, ref_hidden, atol=1e-5, rtol=1e-5)


def test_cosyvoice3_lm_inference_and_bistream_with_stop_event() -> None:
    torch.manual_seed(0)
    encoder = Qwen2Encoder(config=_tiny_qwen_config()).eval()
    lm_cfg = LLMConfig(
        input_size=32,
        output_size=32,
        speech_token_size=64,
        extended_token_pad=16,
        mix_ratio=(2, 3),
        min_token_text_ratio=1.0,
        max_token_text_ratio=3.0,
    )
    eop_id = 10
    lm = CosyVoice3LM(encoder, config=lm_cfg, end_of_prompt_id=eop_id).eval()

    # Verify exact checkpoint parameter names
    keys = set(lm.state_dict().keys())
    assert "llm_decoder.weight" in keys
    assert "speech_embedding.weight" in keys
    assert any(k.startswith("llm.model.model.layers.0.") for k in keys)

    # Missing <|endofprompt|> raises ValueError
    with pytest.raises(ValueError, match="endofprompt"):
        list(
            lm.inference(
                text=torch.tensor([[1, 2, 3]], dtype=torch.int32),
                text_len=torch.tensor([3], dtype=torch.int32),
                prompt_text=torch.zeros((1, 0), dtype=torch.int32),
                prompt_text_len=torch.tensor([0], dtype=torch.int32),
                prompt_speech_token=torch.zeros((1, 0), dtype=torch.int32),
                prompt_speech_token_len=torch.tensor([0], dtype=torch.int32),
            )
        )

    tokens = list(
        lm.inference(
            text=torch.tensor([[eop_id, 5, 6]], dtype=torch.int32),
            text_len=torch.tensor([3], dtype=torch.int32),
            prompt_text=torch.zeros((1, 0), dtype=torch.int32),
            prompt_text_len=torch.tensor([0], dtype=torch.int32),
            prompt_speech_token=torch.tensor([[1, 2]], dtype=torch.int32),
            prompt_speech_token_len=torch.tensor([2], dtype=torch.int32),
        )
    )
    assert len(tokens) >= 1
    assert all(0 <= t < lm_cfg.speech_token_size for t in tokens)

    # Bi-streaming with incremental text chunks
    stop = threading.Event()
    bistream_tokens = list(
        lm.inference_bistream(
            text_tokens_iter=iter(
                [
                    torch.tensor([[11, 12]], dtype=torch.int32),
                    torch.tensor([[13, 14]], dtype=torch.int32),
                ]
            ),
            prompt_text=torch.tensor([[1, eop_id, 2]], dtype=torch.int32),
            prompt_speech_token=torch.tensor([[3, 4]], dtype=torch.int32),
            max_tokens=12,
            stop_event=stop,
        )
    )
    assert all(0 <= t < lm_cfg.speech_token_size for t in bistream_tokens)


def test_vectorized_ras_and_stop_token_masking() -> None:
    torch.manual_seed(7)
    log_probs = torch.full((100,), -10.0)
    log_probs[42] = 5.0
    assert nucleus_sampling(log_probs, top_p=0.8, top_k=10) == 42

    # When token 42 already repeated in window, RAS penalizes it and draws another token
    picked = ras_sampling(
        log_probs, decoded_tokens=[42, 42], top_p=0.8, top_k=10, win_size=10, tau_r=0.1
    )
    assert picked != 42

    # When ignore_eos=True, stop token 90 must never be sampled even if highest logit
    eos_scores = torch.full((100,), -5.0)
    eos_scores[90] = 10.0
    eos_scores[7] = 4.0
    sampled = sample_speech_token(
        eos_scores,
        decoded_tokens=[],
        ignore_eos=True,
        stop_token_ids=[90, 91],
        top_p=0.9,
        top_k=5,
    )
    assert sampled == 7


def test_flow_dit_and_hift_forward_shapes_and_state_dict_keys() -> None:
    torch.manual_seed(1)
    flow_cfg = FlowConfig(
        input_size=80,
        output_size=80,
        spk_embed_dim=192,
        vocab_size=128,
        pre_lookahead_len=3,
        pre_lookahead_channels=64,
        n_timesteps=2,
        dit_dim=64,
        dit_depth=2,
        dit_heads=4,
        dit_dim_head=16,
        dit_ff_mult=2,
        chunk_size=4,
    )
    flow = CausalMaskedDiffWithDiT(flow_cfg).eval()
    flow_keys = set(flow.state_dict().keys())
    # Critical: persistent inv_freq buffer required for strict=True loading of flow.pt
    assert "decoder.estimator.rotary_embed.inv_freq" in flow_keys
    assert "pre_lookahead_layer.conv1.weight" in flow_keys
    assert "decoder.estimator.transformer_blocks.0.attn.to_q.weight" in flow_keys
    assert "decoder.estimator.transformer_blocks.0.ff.ff.0.0.weight" in flow_keys

    mel_out = flow.inference(
        token=torch.randint(0, 128, (1, 8), dtype=torch.int32),
        token_len=torch.tensor([8], dtype=torch.int32),
        prompt_token=torch.randint(0, 128, (1, 4), dtype=torch.int32),
        prompt_token_len=torch.tensor([4], dtype=torch.int32),
        prompt_feat=torch.randn(1, 8, 80),
        embedding=torch.randn(1, 192),
        streaming=True,
        finalize=True,
    )
    assert mel_out.shape == (1, 80, 16)
    assert torch.isfinite(mel_out).all()

    hift_cfg = HiFTConfig(
        in_channels=80,
        base_channels=32,
        upsample_rates=(4, 2),
        upsample_kernel_sizes=(8, 4),
        source_resblock_kernel_sizes=(3, 5),
        source_resblock_dilation_sizes=((1, 3), (1, 3)),
        resblock_kernel_sizes=(3, 5),
        resblock_dilation_sizes=((1, 3), (1, 3)),
        f0_cond_channels=32,
    )
    hift = CausalHiFTGenerator(hift_cfg)
    hift.prepare_for_inference(torch.device("cpu"))
    assert next(hift.f0_predictor.parameters()).dtype == torch.float64

    wav, _src = hift.inference(mel_out, finalize=True)
    assert wav.ndim == 2 and wav.shape[0] == 1 and wav.shape[1] > 0
    assert torch.isfinite(wav).all()

    # Verify legacy HiFT state_dict key migration
    migrated = normalize_hift_state_dict(
        {
            "generator.conv_pre.weight_g": torch.ones(1),
            "generator.conv_pre.weight_v": torch.ones(1),
            "generator.conv_pre.bias": torch.zeros(1),
        }
    )
    assert "conv_pre.parametrizations.weight.original0" in migrated
    assert "conv_pre.parametrizations.weight.original1" in migrated
    assert "conv_pre.bias" in migrated

    # Verify DiT standalone forward
    dit = DiT(dim=64, depth=1, heads=4, dim_head=16, mel_dim=80, mu_dim=80, spk_dim=80).eval()
    x = torch.randn(2, 80, 12)
    mask = torch.ones(2, 1, 12)
    out = dit(x, mask, x, torch.tensor([0.5, 0.5]), torch.randn(2, 80), x, streaming=False)
    assert out.shape == (2, 80, 12)


def test_event_driven_pipeline_streaming_is_immediate_without_polling_delay() -> None:
    """Confirm Condition-based streaming delivers chunks promptly without 100ms polling sleeps."""

    class _StubFlow:
        token_mel_ratio = 2
        pre_lookahead_len = 2

        def inference(self, *, token: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            return torch.zeros((1, 80, token.shape[1] * 2), dtype=torch.float32)

    class _StubHiFT:
        def inference(
            self, *, speech_feat: torch.Tensor, finalize: bool = True
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.full((1, speech_feat.shape[2] * 4), 0.1, dtype=torch.float32), torch.zeros(
                1, 1, 1
            )

    class _StubTokenizer:
        end_of_prompt_id = 10

        def encode(self, text: str) -> list[int]:
            return [10, 1, 2, 3]

    class _StubTextFrontend:
        def normalize(self, text: str, *, split: bool = True, enabled: bool = True) -> list[str]:
            return [text]

    class _StubLLM:
        def inference(self, **kwargs: Any) -> Any:
            yield from range(1, 16)

    cfg = CosyVoice3Config(token_hop_len=4, stream_scale_factor=1)
    pipeline = CosyVoice3Pipeline(
        config=cfg,
        device=torch.device("cpu"),
        autocast_dtype=torch.float32,
        tokenizer=_StubTokenizer(),  # type: ignore[arg-type]
        text_frontend=_StubTextFrontend(),  # type: ignore[arg-type]
        onnx_frontend=None,  # type: ignore[arg-type]
        llm=_StubLLM(),  # type: ignore[arg-type]
        flow=_StubFlow(),  # type: ignore[arg-type]
        hift=_StubHiFT(),  # type: ignore[arg-type]
    )
    speaker = SpeakerFeatures(
        speech_token=torch.zeros((1, 4), dtype=torch.int32),
        speech_feat=torch.zeros((1, 8, 80), dtype=torch.float32),
        embedding=torch.zeros((1, 192), dtype=torch.float32),
    )

    t0 = time.perf_counter()
    chunks = list(
        pipeline.synthesize_cross_lingual("Hello", speaker=speaker, stream=True, speed=1.0)
    )
    elapsed = time.perf_counter() - t0
    assert len(chunks) >= 2
    # Upstream 0.1s sleep loop across 4 hops would take >= 0.3s; Condition signaling finishes in ms.
    assert elapsed < 0.25


def test_pipeline_does_not_mutate_caller_stop_event_and_handles_bistream_without_transcript() -> (
    None
):
    """Regression test for P0 stop_event mutation, multi-segment streaming, and bistream gating."""
    observed_llm_calls: list[dict[str, Any]] = []

    class _StubFlow:
        token_mel_ratio = 2
        pre_lookahead_len = 2

        def inference(self, *, token: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            return torch.zeros((1, 80, token.shape[1] * 2), dtype=torch.float32)

    class _StubHiFT:
        def inference(
            self, *, speech_feat: torch.Tensor, finalize: bool = True
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.full((1, speech_feat.shape[2] * 4), 0.1, dtype=torch.float32), torch.zeros(
                1, 1, 1
            )

    class _StubTokenizer:
        end_of_prompt_id = 10

        def encode(self, text: str) -> list[int]:
            if "<|endofprompt|>" in text:
                prefix, _, rest = text.partition("<|endofprompt|>")
                ids = [1, 10] if prefix else [10]
                if rest.strip():
                    ids.extend([2, 3])
                return ids
            return [4, 5, 6]

    class _StubTextFrontend:
        def normalize(self, text: str, *, split: bool = True, enabled: bool = True) -> list[str]:
            return ["seg1", "seg2"] if split else [text]

    class _StubLLM:
        def inference(self, **kwargs: Any) -> Any:
            observed_llm_calls.append({"fn": "inference", **kwargs})
            yield from range(1, 10)

        def inference_bistream(self, **kwargs: Any) -> Any:
            observed_llm_calls.append({"fn": "bistream", **kwargs})
            for _ in kwargs["text_tokens_iter"]:
                pass
            yield from range(1, 10)

    cfg = CosyVoice3Config(token_hop_len=4, stream_scale_factor=1)
    pipeline = CosyVoice3Pipeline(
        config=cfg,
        device=torch.device("cpu"),
        autocast_dtype=torch.float32,
        tokenizer=_StubTokenizer(),  # type: ignore[arg-type]
        text_frontend=_StubTextFrontend(),  # type: ignore[arg-type]
        onnx_frontend=None,  # type: ignore[arg-type]
        llm=_StubLLM(),  # type: ignore[arg-type]
        flow=_StubFlow(),  # type: ignore[arg-type]
        hift=_StubHiFT(),  # type: ignore[arg-type]
    )
    speaker = SpeakerFeatures(
        speech_token=torch.ones((1, 12), dtype=torch.int32),
        speech_feat=torch.zeros((1, 24, 80), dtype=torch.float32),
        embedding=torch.zeros((1, 192), dtype=torch.float32),
    )

    caller_stop = threading.Event()
    # 1. Cross-lingual multi-segment buffered must run BOTH segments and never set caller_stop
    buffered = list(
        pipeline.synthesize_cross_lingual(
            "Hello. World.", speaker=speaker, stream=False, stop_event=caller_stop
        )
    )
    assert len(buffered) == 2
    assert not caller_stop.is_set()
    assert len(observed_llm_calls) == 2
    assert observed_llm_calls[0]["prompt_text"].shape[1] == 2  # prefix header separated cleanly
    assert observed_llm_calls[0]["text"].shape[1] == 3  # only utterance body in text_len

    # 2. Bistream without reference transcript passes EMPTY prompt_speech_token to LLM
    bi_chunks = list(
        pipeline.synthesize_bistream(
            iter(["Hello ", "world"]),
            prompt_text="You are a helpful assistant.<|endofprompt|>",
            speaker=speaker,
            stop_event=caller_stop,
        )
    )
    assert len(bi_chunks) >= 1
    assert not caller_stop.is_set()
    bi_call = observed_llm_calls[-1]
    assert bi_call["fn"] == "bistream"
    assert bi_call["prompt_speech_token"].shape[1] == 0

    # 3. RoPE inv_freq buffers stay float32 even after casting models to bfloat16
    flow_cfg = FlowConfig(dit_dim=64, dit_depth=1, dit_heads=2, dit_dim_head=32)
    flow = CausalMaskedDiffWithDiT(flow_cfg).to(dtype=torch.bfloat16)
    assert isinstance(flow.decoder.estimator, DiT)
    assert flow.decoder.estimator.rotary_embed.inv_freq.dtype == torch.float32

    qwen_enc = Qwen2Encoder(config=_tiny_qwen_config())
    qwen_enc.to(dtype=torch.bfloat16)
    qwen_enc.preserve_fp32_rotary()
    assert qwen_enc.model.model.rotary_emb.inv_freq.dtype == torch.float32
