"""CosyVoice 3.0 Diffusion Transformer (DiT) acoustic estimator.

Self-contained PyTorch implementation with exact state_dict parity against
FunAudioLLM/Fun-CosyVoice3-0.5B-2512 (flow.pt), eliminating x-transformers and torchaudio.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import nn


def make_pad_mask(lengths: torch.Tensor, max_len: int = 0) -> torch.Tensor:
    """Return boolean mask of shape ``(B, T)`` where True marks padded positions."""
    batch_size = lengths.size(0)
    resolved_max = max_len if max_len > 0 else int(lengths.max().item())
    seq_range = torch.arange(0, resolved_max, dtype=torch.int64, device=lengths.device)
    return seq_range.unsqueeze(0).expand(batch_size, resolved_max) >= lengths.unsqueeze(-1)


def subsequent_chunk_mask(
    size: int,
    chunk_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Create causal block-chunk attention mask of shape ``(size, size)``."""
    pos_idx = torch.arange(size, device=device)
    block_end = (torch.div(pos_idx, chunk_size, rounding_mode="trunc") + 1) * chunk_size
    return pos_idx.unsqueeze(0) < block_end.unsqueeze(1)


def build_dit_chunk_mask(
    seq_len: int,
    mask: torch.Tensor,
    *,
    streaming: bool,
    static_chunk_size: int,
) -> torch.Tensor:
    """Build 4D boolean SDPA attention mask ``(B, 1, T, T)`` for DiT blocks."""
    mask_bool = mask.bool()
    if streaming and static_chunk_size > 0:
        chunk_mask = subsequent_chunk_mask(seq_len, static_chunk_size, mask.device).unsqueeze(0)
        attn_mask = mask_bool & chunk_mask
    else:
        attn_mask = mask_bool.repeat(1, seq_len, 1)

    empty_rows = attn_mask.sum(dim=-1) == 0
    attn_mask = attn_mask | empty_rows.unsqueeze(-1)
    return attn_mask.unsqueeze(1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    paired = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = paired.unbind(dim=-1)
    rotated = torch.stack((-x2, x1), dim=-1)
    return rearrange(rotated, "... d r -> ... (d r)")


def apply_rotary_pos_emb(
    t: torch.Tensor,
    freqs: torch.Tensor,
    scale: float | torch.Tensor = 1.0,
) -> torch.Tensor:
    """Apply partial interleaved rotary embedding matching x_transformers semantics."""
    orig_dtype = t.dtype
    rot_dim = freqs.shape[-1]
    seq_len = t.shape[-2]

    with torch.amp.autocast(device_type=t.device.type, enabled=False):
        t_fp32 = t.float()
        freqs_fp32 = freqs[..., -seq_len:, :].float()
        scale_fp32 = scale[..., -seq_len:, :].float() if isinstance(scale, torch.Tensor) else scale

        t_rot, t_pass = t_fp32[..., :rot_dim], t_fp32[..., rot_dim:]
        cos = freqs_fp32.cos() * scale_fp32
        sin = freqs_fp32.sin() * scale_fp32
        t_rot = (t_rot * cos) + (_rotate_half(t_rot) * sin)
        out = torch.cat((t_rot, t_pass), dim=-1)
    return out.to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """Exact replica of x_transformers.RotaryEmbedding (keeps persistent fp32 ``inv_freq``)."""

    inv_freq: torch.Tensor

    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=True)

    def _apply(self, fn: object, recurse: bool = True) -> RotaryEmbedding:
        # Preserve exact float32 precision for inv_freq even when parent Flow is cast to bf16/fp16.
        orig_fp32 = self.inv_freq.detach().float().clone()
        super()._apply(fn, recurse=recurse)  # type: ignore[no-untyped-call]
        self.inv_freq.data = orig_fp32.to(device=self.inv_freq.device, dtype=torch.float32)
        return self

    def forward_from_seq_len(self, seq_len: int) -> tuple[torch.Tensor, float]:
        positions = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        with torch.amp.autocast(device_type=self.inv_freq.device.type, enabled=False):
            freqs = torch.einsum("i,j->ij", positions, self.inv_freq.float())
            freqs = torch.stack((freqs, freqs), dim=-1)
            freqs = rearrange(freqs, "... d r -> ... (d r)").unsqueeze(0)
        return freqs, 1.0


class SinusPositionEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor, scale: float = 1000.0) -> torch.Tensor:
        half_dim = self.dim // 2
        emb_scale = math.log(10000.0) / (half_dim - 1)
        freqs = torch.exp(torch.arange(half_dim, device=x.device, dtype=torch.float32) * -emb_scale)
        args = scale * x.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat((args.sin(), args.cos()), dim=-1)


class TimestepEmbedding(nn.Module):
    def __init__(self, dim: int, freq_embed_dim: int = 256) -> None:
        super().__init__()
        self.time_embed = SinusPositionEmbedding(freq_embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(freq_embed_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        hidden = self.time_embed(timestep).to(timestep.dtype)
        out: torch.Tensor = self.time_mlp(hidden)
        return out


class CausalConvPositionEmbedding(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 31, groups: int = 16) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd.")
        self.kernel_size = kernel_size
        self.conv1 = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size, groups=groups, padding=0),
            nn.Mish(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size, groups=groups, padding=0),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is not None:
            x = x.masked_fill(~mask[..., None], 0.0)

        h = x.permute(0, 2, 1)
        h = F.pad(h, (self.kernel_size - 1, 0))
        h = self.conv1(h)
        h = F.pad(h, (self.kernel_size - 1, 0))
        h = self.conv2(h)
        out: torch.Tensor = h.permute(0, 2, 1)

        if mask is not None:
            out = out.masked_fill(~mask[..., None], 0.0)
        return out


class InputEmbedding(nn.Module):
    def __init__(
        self,
        mel_dim: int,
        text_dim: int,
        out_dim: int,
        spk_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.spk_dim = 0 if spk_dim is None else spk_dim
        self.proj = nn.Linear(mel_dim * 2 + text_dim + self.spk_dim, out_dim)
        self.conv_pos_embed = CausalConvPositionEmbedding(dim=out_dim)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        text_embed: torch.Tensor,
        spks: torch.Tensor,
    ) -> torch.Tensor:
        parts = [x, cond, text_embed]
        if self.spk_dim > 0:
            parts.append(repeat(spks, "b c -> b t c", t=x.shape[1]))
        projected: torch.Tensor = self.proj(torch.cat(parts, dim=-1))
        out: torch.Tensor = self.conv_pos_embed(projected) + projected
        return out


class AdaLayerNormZero(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, dim * 6)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,
        emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        params = self.linear(self.silu(emb))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = torch.chunk(
            params, 6, dim=1
        )
        modulated = self.norm(x) * (1.0 + scale_msa[:, None]) + shift_msa[:, None]
        return modulated, gate_msa, shift_mlp, scale_mlp, gate_mlp


class AdaLayerNormZeroFinal(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, dim * 2)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        params = self.linear(self.silu(emb))
        scale, shift = torch.chunk(params, 2, dim=1)
        out: torch.Tensor = self.norm(x) * (1.0 + scale)[:, None, :] + shift[:, None, :]
        return out


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        dim_out: int | None = None,
        mult: int = 4,
        dropout: float = 0.0,
        approximate: str = "tanh",
    ) -> None:
        super().__init__()
        inner_dim = int(dim * mult)
        resolved_out = dim if dim_out is None else dim_out
        project_in = nn.Sequential(nn.Linear(dim, inner_dim), nn.GELU(approximate=approximate))
        self.ff = nn.Sequential(project_in, nn.Dropout(dropout), nn.Linear(inner_dim, resolved_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.ff(x)
        return out


class DiTAttention(nn.Module):
    """Self-attention preserving exact CosyVoice 3.0 state_dict keys (to_q/k/v, to_out.0)."""

    def __init__(
        self,
        dim: int,
        *,
        heads: int = 16,
        dim_head: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head
        self.inner_dim = heads * dim_head

        self.to_q = nn.Linear(dim, self.inner_dim)
        self.to_k = nn.Linear(dim, self.inner_dim)
        self.to_v = nn.Linear(dim, self.inner_dim)
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, dim), nn.Dropout(dropout)])

    def forward(
        self,
        x: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        rope: tuple[torch.Tensor, float | torch.Tensor] | None = None,
    ) -> torch.Tensor:
        batch_size = x.shape[0]
        query = self.to_q(x)
        key = self.to_k(x)
        value = self.to_v(x)

        if rope is not None:
            freqs, xpos_scale = rope
            q_scale = xpos_scale
            k_scale = (
                xpos_scale**-1.0 if not isinstance(xpos_scale, float) or xpos_scale != 1.0 else 1.0
            )
            query = apply_rotary_pos_emb(query, freqs, q_scale)
            key = apply_rotary_pos_emb(key, freqs, k_scale)

        query = query.view(batch_size, -1, self.heads, self.dim_head).transpose(1, 2)
        key = key.view(batch_size, -1, self.heads, self.dim_head).transpose(1, 2)
        value = value.view(batch_size, -1, self.heads, self.dim_head).transpose(1, 2)

        attn_mask: torch.Tensor | None = None
        if mask is not None:
            attn_mask = mask
            if attn_mask.ndim == 2:
                attn_mask = (
                    attn_mask.unsqueeze(1)
                    .unsqueeze(1)
                    .expand(batch_size, self.heads, query.shape[-2], key.shape[-2])
                )

        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
        )
        out = out.transpose(1, 2).reshape(batch_size, -1, self.inner_dim).to(query.dtype)
        out = self.to_out[0](out)
        out = self.to_out[1](out)

        if mask is not None:
            row_mask = mask.unsqueeze(-1) if mask.ndim == 2 else mask[:, 0, -1].unsqueeze(-1)
            out = out.masked_fill(~row_mask, 0.0)
        result: torch.Tensor = out
        return result


class DiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        *,
        ff_mult: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attn_norm = AdaLayerNormZero(dim)
        self.attn = DiTAttention(dim=dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.ff_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = FeedForward(dim=dim, mult=ff_mult, dropout=dropout, approximate="tanh")

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        rope: tuple[torch.Tensor, float | torch.Tensor] | None = None,
    ) -> torch.Tensor:
        norm, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.attn_norm(x, emb=t)
        attn_out = self.attn(norm, mask=mask, rope=rope)
        x = x + gate_msa.unsqueeze(1) * attn_out

        ff_in = self.ff_norm(x) * (1.0 + scale_mlp[:, None]) + shift_mlp[:, None]
        out: torch.Tensor = x + gate_mlp.unsqueeze(1) * self.ff(ff_in)
        return out


class DiT(nn.Module):
    """CosyVoice 3.0 22-layer Diffusion Transformer estimator."""

    def __init__(
        self,
        *,
        dim: int = 1024,
        depth: int = 22,
        heads: int = 16,
        dim_head: int = 64,
        dropout: float = 0.1,
        ff_mult: int = 2,
        mel_dim: int = 80,
        mu_dim: int | None = 80,
        spk_dim: int | None = 80,
        out_channels: int = 80,
        static_chunk_size: int = 50,
        num_decoding_left_chunks: int = -1,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.out_channels = out_channels
        self.static_chunk_size = static_chunk_size
        self.num_decoding_left_chunks = num_decoding_left_chunks

        self.time_embed = TimestepEmbedding(dim)
        self.input_embed = InputEmbedding(
            mel_dim, mel_dim if mu_dim is None else mu_dim, dim, spk_dim
        )
        self.rotary_embed = RotaryEmbedding(dim_head)
        self.transformer_blocks = nn.ModuleList(
            [
                DiTBlock(dim=dim, heads=heads, dim_head=dim_head, ff_mult=ff_mult, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.norm_out = AdaLayerNormZeroFinal(dim)
        self.proj_out = nn.Linear(dim, mel_dim)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        mu: torch.Tensor,
        t: torch.Tensor,
        spks: torch.Tensor,
        cond: torch.Tensor,
        *,
        streaming: bool = False,
    ) -> torch.Tensor:
        x_seq = x.transpose(1, 2)
        mu_seq = mu.transpose(1, 2)
        cond_seq = cond.transpose(1, 2)

        batch_size, seq_len = x_seq.shape[0], x_seq.shape[1]
        if t.ndim == 0:
            t = t.repeat(batch_size)

        t_emb = self.time_embed(t)
        h = self.input_embed(x_seq, cond_seq, mu_seq, spks)
        rope = self.rotary_embed.forward_from_seq_len(seq_len)
        attn_mask = build_dit_chunk_mask(
            seq_len, mask, streaming=streaming, static_chunk_size=self.static_chunk_size
        )

        for block in self.transformer_blocks:
            h = block(h, t_emb, mask=attn_mask, rope=rope)

        h = self.norm_out(h, t_emb)
        projected: torch.Tensor = self.proj_out(h)
        return projected.transpose(1, 2)
