"""CosyVoice 3.0 Causal Masked Diffusion Flow Matching module (matcha-tts-free)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from cosyvoice_api.models.cosyvoice3.config import FlowConfig
from cosyvoice_api.models.cosyvoice3.dit import DiT, make_pad_mask


class PreLookaheadLayer(nn.Module):
    """Causal pre-lookahead convolution stack matching CosyVoice 3.0 flow.pt."""

    def __init__(
        self, in_channels: int = 80, channels: int = 1024, pre_lookahead_len: int = 3
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.pre_lookahead_len = pre_lookahead_len
        self.conv1 = nn.Conv1d(
            in_channels, channels, kernel_size=pre_lookahead_len + 1, stride=1, padding=0
        )
        self.conv2 = nn.Conv1d(channels, in_channels, kernel_size=3, stride=1, padding=0)

    def forward(self, inputs: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        outputs = inputs.transpose(1, 2).contiguous()
        if context is None or context.numel() == 0:
            outputs = F.pad(outputs, (0, self.pre_lookahead_len), mode="constant", value=0.0)
        else:
            ctx = context.transpose(1, 2).contiguous()
            if ctx.size(2) != self.pre_lookahead_len:
                raise ValueError(
                    f"Expected context length {self.pre_lookahead_len}, got {ctx.size(2)}."
                )
            outputs = torch.cat([outputs, ctx], dim=2)
        outputs = F.leaky_relu(self.conv1(outputs))
        outputs = F.pad(outputs, (self.conv2.kernel_size[0] - 1, 0), mode="constant", value=0.0)
        outputs = self.conv2(outputs).transpose(1, 2).contiguous()
        result: torch.Tensor = outputs + inputs
        return result


class CausalConditionalCFM(nn.Module):
    """Pure-PyTorch Conditional Flow Matching Euler ODE solver (replaces matcha BASECFM)."""

    def __init__(
        self,
        estimator: nn.Module,
        *,
        in_channels: int = 240,
        sigma_min: float = 1e-6,
        t_scheduler: str = "cosine",
        inference_cfg_rate: float = 0.7,
        max_noise_frames: int = 50 * 300,
    ) -> None:
        super().__init__()
        self.n_feats = in_channels
        self.sigma_min = sigma_min
        self.t_scheduler = t_scheduler
        self.inference_cfg_rate = inference_cfg_rate
        self.estimator = estimator

        # Deterministic fixed Gaussian noise bank for streaming chunk continuity.
        gen = torch.Generator(device="cpu").manual_seed(0)
        self.rand_noise = torch.randn((1, 80, max_noise_frames), generator=gen, dtype=torch.float32)

    def _get_noise(self, length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if length <= self.rand_noise.size(2):
            return self.rand_noise[:, :, :length].to(device=device, dtype=dtype)
        # Extend deterministically for exceptionally long utterances (> 300s).
        gen = torch.Generator(device="cpu").manual_seed(0)
        return torch.randn((1, 80, length), generator=gen, dtype=torch.float32).to(
            device=device, dtype=dtype
        )

    @torch.inference_mode()
    def forward(
        self,
        mu: torch.Tensor,
        mask: torch.Tensor,
        *,
        n_timesteps: int = 10,
        temperature: float = 1.0,
        spks: torch.Tensor,
        cond: torch.Tensor,
        streaming: bool = False,
    ) -> torch.Tensor:
        z = self._get_noise(mu.size(2), mu.device, torch.float32) * temperature
        t_span = torch.linspace(0.0, 1.0, n_timesteps + 1, device=mu.device, dtype=torch.float32)
        if self.t_scheduler == "cosine":
            t_span = 1.0 - torch.cos(t_span * 0.5 * torch.pi)
        return self._solve_euler(
            z,
            t_span=t_span,
            mu=mu,
            mask=mask,
            spks=spks,
            cond=cond,
            streaming=streaming,
        )

    def _solve_euler(
        self,
        x: torch.Tensor,
        *,
        t_span: torch.Tensor,
        mu: torch.Tensor,
        mask: torch.Tensor,
        spks: torch.Tensor,
        cond: torch.Tensor,
        streaming: bool = False,
    ) -> torch.Tensor:
        x_fp32 = x.float()
        t = t_span[0].unsqueeze(0)
        dt = t_span[1] - t_span[0]
        dtype = spks.dtype
        device = x_fp32.device
        seq_len = x_fp32.size(2)

        x_in = torch.zeros((2, 80, seq_len), device=device, dtype=dtype)
        mask_in = torch.zeros((2, 1, seq_len), device=device, dtype=dtype)
        mu_in = torch.zeros((2, 80, seq_len), device=device, dtype=dtype)
        t_in = torch.zeros((2,), device=device, dtype=dtype)
        spks_in = torch.zeros((2, 80), device=device, dtype=dtype)
        cond_in = torch.zeros((2, 80, seq_len), device=device, dtype=dtype)

        for step in range(1, len(t_span)):
            x_in[:] = x_fp32.to(dtype)
            mask_in[:] = mask
            mu_in[0] = mu
            t_in[:] = t.to(dtype)
            spks_in[0] = spks
            cond_in[0] = cond

            dphi_dt = self.estimator(
                x_in,
                mask_in,
                mu_in,
                t_in,
                spks_in,
                cond_in,
                streaming=streaming,
            ).float()
            cond_pred, uncond_pred = torch.split(dphi_dt, [x_fp32.size(0), x_fp32.size(0)], dim=0)
            guided = (
                1.0 + self.inference_cfg_rate
            ) * cond_pred - self.inference_cfg_rate * uncond_pred
            x_fp32 = x_fp32 + dt * guided
            t = t + dt
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t

        return x_fp32


class CausalMaskedDiffWithDiT(nn.Module):
    """CosyVoice 3.0 token-to-mel flow model with exact flow.pt parameter naming."""

    def __init__(self, config: FlowConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or FlowConfig()
        self.input_size = self.cfg.input_size
        self.output_size = self.cfg.output_size
        self.vocab_size = self.cfg.vocab_size
        self.input_frame_rate = self.cfg.input_frame_rate
        self.token_mel_ratio = self.cfg.token_mel_ratio
        self.pre_lookahead_len = self.cfg.pre_lookahead_len

        self.input_embedding = nn.Embedding(self.cfg.vocab_size, self.cfg.input_size)
        self.spk_embed_affine_layer = nn.Linear(self.cfg.spk_embed_dim, self.cfg.output_size)
        self.pre_lookahead_layer = PreLookaheadLayer(
            in_channels=self.cfg.input_size,
            channels=self.cfg.pre_lookahead_channels,
            pre_lookahead_len=self.cfg.pre_lookahead_len,
        )
        estimator = DiT(
            dim=self.cfg.dit_dim,
            depth=self.cfg.dit_depth,
            heads=self.cfg.dit_heads,
            dim_head=self.cfg.dit_dim_head,
            dropout=self.cfg.dit_dropout,
            ff_mult=self.cfg.dit_ff_mult,
            mel_dim=self.cfg.output_size,
            mu_dim=self.cfg.output_size,
            spk_dim=self.cfg.output_size,
            out_channels=self.cfg.output_size,
            static_chunk_size=self.cfg.static_chunk_size,
            num_decoding_left_chunks=self.cfg.num_decoding_left_chunks,
        )
        self.decoder = CausalConditionalCFM(
            estimator=estimator,
            in_channels=240,
            sigma_min=self.cfg.sigma_min,
            t_scheduler=self.cfg.t_scheduler,
            inference_cfg_rate=self.cfg.inference_cfg_rate,
        )

    @torch.inference_mode()
    def inference(
        self,
        *,
        token: torch.Tensor,
        token_len: torch.Tensor,
        prompt_token: torch.Tensor,
        prompt_token_len: torch.Tensor,
        prompt_feat: torch.Tensor,
        embedding: torch.Tensor,
        streaming: bool = False,
        finalize: bool = True,
    ) -> torch.Tensor:
        if token.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got {token.shape[0]}.")

        weight_dtype = self.spk_embed_affine_layer.weight.dtype
        spk = self.spk_embed_affine_layer(F.normalize(embedding.float(), dim=1).to(weight_dtype))
        combined_tokens = torch.cat([prompt_token, token], dim=1)
        combined_len = prompt_token_len + token_len
        token_mask = (~make_pad_mask(combined_len)).unsqueeze(-1).to(spk.dtype)
        embedded = self.input_embedding(torch.clamp(combined_tokens, min=0)) * token_mask

        if finalize:
            h = self.pre_lookahead_layer(embedded)
        else:
            h = self.pre_lookahead_layer(
                embedded[:, : -self.pre_lookahead_len],
                context=embedded[:, -self.pre_lookahead_len :],
            )
        h = h.repeat_interleave(self.token_mel_ratio, dim=1)

        mel_len1 = prompt_feat.shape[1]
        mel_len2 = h.shape[1] - mel_len1

        conds = torch.zeros(
            (1, mel_len1 + mel_len2, self.output_size), device=h.device, dtype=h.dtype
        )
        if mel_len1 > 0:
            conds[:, :mel_len1] = prompt_feat.to(dtype=h.dtype)
        conds = conds.transpose(1, 2)

        total_mel_len = torch.tensor([mel_len1 + mel_len2], device=h.device)
        mel_mask = (~make_pad_mask(total_mel_len)).to(h.dtype)

        feat: torch.Tensor = self.decoder(
            mu=h.transpose(1, 2).contiguous(),
            mask=mel_mask.unsqueeze(1),
            n_timesteps=self.cfg.n_timesteps,
            spks=spk,
            cond=conds,
            streaming=streaming,
        )
        feat = feat[:, :, mel_len1:]
        if feat.shape[2] != mel_len2:
            raise RuntimeError(
                f"Flow output length mismatch: expected {mel_len2}, got {feat.shape[2]}."
            )
        return feat.float()
