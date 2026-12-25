"""Typed configuration for CosyVoice 3.0 pure-inference models."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """CosyVoice3LM architectural parameters matching Fun-CosyVoice3-0.5B-2512."""

    input_size: int = 896
    output_size: int = 896
    speech_token_size: int = 6561
    extended_token_pad: int = 200
    mix_ratio: tuple[int, int] = (5, 15)
    top_p: float = 0.8
    top_k: int = 25
    ras_win_size: int = 10
    ras_tau_r: float = 0.1
    min_token_text_ratio: float = 2.0
    max_token_text_ratio: float = 20.0


@dataclass(frozen=True, slots=True)
class FlowConfig:
    """CausalMaskedDiffWithDiT parameters matching Fun-CosyVoice3-0.5B-2512."""

    input_size: int = 80
    output_size: int = 80
    spk_embed_dim: int = 192
    vocab_size: int = 6561
    input_frame_rate: int = 25
    token_mel_ratio: int = 2
    pre_lookahead_len: int = 3
    pre_lookahead_channels: int = 1024
    # CFM parameters
    sigma_min: float = 1e-6
    t_scheduler: str = "cosine"
    inference_cfg_rate: float = 0.7
    n_timesteps: int = 10
    # DiT estimator parameters
    dit_dim: int = 1024
    dit_depth: int = 22
    dit_heads: int = 16
    dit_dim_head: int = 64
    dit_ff_mult: int = 2
    dit_dropout: float = 0.1
    chunk_size: int = 25
    num_decoding_left_chunks: int = -1

    @property
    def static_chunk_size(self) -> int:
        return self.chunk_size * self.token_mel_ratio


@dataclass(frozen=True, slots=True)
class HiFTConfig:
    """CausalHiFTGenerator parameters matching Fun-CosyVoice3-0.5B-2512."""

    in_channels: int = 80
    base_channels: int = 512
    nb_harmonics: int = 8
    sampling_rate: int = 24000
    nsf_alpha: float = 0.1
    nsf_sigma: float = 0.003
    nsf_voiced_threshold: float = 10.0
    upsample_rates: tuple[int, ...] = (8, 5, 3)
    upsample_kernel_sizes: tuple[int, ...] = (16, 11, 7)
    istft_n_fft: int = 16
    istft_hop_len: int = 4
    resblock_kernel_sizes: tuple[int, ...] = (3, 7, 11)
    resblock_dilation_sizes: tuple[tuple[int, ...], ...] = (
        (1, 3, 5),
        (1, 3, 5),
        (1, 3, 5),
    )
    source_resblock_kernel_sizes: tuple[int, ...] = (7, 7, 11)
    source_resblock_dilation_sizes: tuple[tuple[int, ...], ...] = (
        (1, 3, 5),
        (1, 3, 5),
        (1, 3, 5),
    )
    lrelu_slope: float = 0.1
    audio_limit: float = 0.99
    conv_pre_look_right: int = 4
    f0_cond_channels: int = 512


@dataclass(frozen=True, slots=True)
class CosyVoice3Config:
    """Top-level pure-inference configuration for Fun-CosyVoice3-0.5B-2512."""

    sample_rate: int = 24000
    reference_sample_rate: int = 16000
    token_hop_len: int = 25
    stream_scale_factor: int = 2
    silent_tokens: tuple[int, ...] = (1, 2, 28, 29, 55, 248, 494, 2241, 2242, 2322, 2323)
    llm: LLMConfig = field(default_factory=LLMConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    hift: HiFTConfig = field(default_factory=HiFTConfig)

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> CosyVoice3Config:
        """Load scalar overrides from cosyvoice3.yaml if present (ignoring HyperPyYAML tags)."""
        yaml_path = model_dir / "cosyvoice3.yaml"
        if not yaml_path.exists():
            return cls()

        class _IgnoreTagsLoader(yaml.SafeLoader):
            pass

        def _ignore_tag(loader: yaml.Loader, _tag_suffix: str, node: yaml.Node) -> Any:
            if isinstance(node, yaml.MappingNode):
                return loader.construct_mapping(node)
            if isinstance(node, yaml.SequenceNode):
                return loader.construct_sequence(node)
            if isinstance(node, yaml.ScalarNode):
                return loader.construct_scalar(node)
            return None

        _IgnoreTagsLoader.add_multi_constructor("!", _ignore_tag)
        with yaml_path.open("r", encoding="utf-8") as fh:
            raw = yaml.load(fh, Loader=_IgnoreTagsLoader) or {}

        sample_rate = int(raw.get("sample_rate", 24000))
        chunk_size = int(raw.get("chunk_size", 25))
        token_frame_rate = int(raw.get("token_frame_rate", 25))
        token_mel_ratio = int(raw.get("token_mel_ratio", 2))
        num_left_chunks = int(raw.get("num_decoding_left_chunks", -1))

        return cls(
            sample_rate=sample_rate,
            token_hop_len=chunk_size,
            flow=FlowConfig(
                input_frame_rate=token_frame_rate,
                token_mel_ratio=token_mel_ratio,
                chunk_size=chunk_size,
                num_decoding_left_chunks=num_left_chunks,
            ),
            hift=HiFTConfig(sampling_rate=sample_rate),
        )
