"""CosyVoice 3.0 Causal HiFTNet Neural Source-Filter Vocoder.

Preserves exact hift.pt parameter keys and keeps CausalConvRNNF0Predictor pinned in
float64 once at load time for causal streaming numerical precision.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import get_window
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from cosyvoice_api.models.cosyvoice3.config import HiFTConfig


class Snake(nn.Module):
    """Periodic Snake activation: ``x + (1 / alpha) * sin^2(alpha * x)``."""

    def __init__(self, in_features: int, alpha: float = 1.0, alpha_logscale: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.alpha_logscale = alpha_logscale
        init_tensor = (
            torch.zeros(in_features) * alpha if alpha_logscale else torch.ones(in_features) * alpha
        )
        self.alpha = nn.Parameter(init_tensor)
        self.no_div_by_zero = 1e-9

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
        return x + (1.0 / (alpha + self.no_div_by_zero)) * torch.pow(torch.sin(x * alpha), 2)


class CausalConv1d(nn.Conv1d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: Literal["zeros", "reflect", "replicate", "circular"] = "zeros",
        causal_type: str = "left",
    ) -> None:
        if stride != 1:
            raise ValueError("CausalConv1d requires stride == 1.")
        if causal_type not in {"left", "right"}:
            raise ValueError(f"Unsupported causal_type: {causal_type!r}")
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
        )
        self.causal_padding = ((kernel_size * dilation - dilation) // 2) * 2 + (kernel_size + 1) % 2
        self.causal_type = causal_type

    def forward(self, x: torch.Tensor, cache: torch.Tensor | None = None) -> torch.Tensor:
        if cache is None or cache.size(2) == 0:
            pad_tensor = torch.zeros(
                (x.shape[0], x.shape[1], self.causal_padding), device=x.device, dtype=x.dtype
            )
        else:
            pad_tensor = cache
        padded = (
            torch.cat([pad_tensor, x], dim=2)
            if self.causal_type == "left"
            else torch.cat([x, pad_tensor], dim=2)
        )
        return super().forward(padded)


class CausalConv1dDownSample(nn.Conv1d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        bias: bool = True,
    ) -> None:
        super().__init__(
            in_channels, out_channels, kernel_size, stride=stride, padding=0, bias=bias
        )
        self.causal_padding = stride - 1

    def forward(self, x: torch.Tensor, cache: torch.Tensor | None = None) -> torch.Tensor:
        if cache is None or cache.size(2) == 0:
            padded = F.pad(x, (self.causal_padding, 0), value=0.0)
        else:
            padded = torch.cat([cache, x], dim=2)
        return super().forward(padded)


class CausalConv1dUpsample(nn.Conv1d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        bias: bool = True,
    ) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=bias)
        self.causal_padding = kernel_size - 1
        self.upsample = nn.Upsample(scale_factor=stride, mode="nearest")

    def forward(self, x: torch.Tensor, cache: torch.Tensor | None = None) -> torch.Tensor:
        up = self.upsample(x)
        if cache is None or cache.size(2) == 0:
            padded = F.pad(up, (self.causal_padding, 0), value=0.0)
        else:
            padded = torch.cat([cache, up], dim=2)
        return super().forward(padded)


class ResBlock(nn.Module):
    def __init__(
        self,
        channels: int = 512,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 3, 5),
    ) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                weight_norm(
                    CausalConv1d(
                        channels, channels, kernel_size, 1, dilation=dilation, causal_type="left"
                    )
                )
                for dilation in dilations
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                weight_norm(
                    CausalConv1d(channels, channels, kernel_size, 1, dilation=1, causal_type="left")
                )
                for _ in dilations
            ]
        )
        self.activations1 = nn.ModuleList(
            [Snake(channels, alpha_logscale=False) for _ in range(len(self.convs1))]
        )
        self.activations2 = nn.ModuleList(
            [Snake(channels, alpha_logscale=False) for _ in range(len(self.convs2))]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for idx in range(len(self.convs1)):
            xt = self.activations1[idx](x)
            xt = self.convs1[idx](xt)
            xt = self.activations2[idx](xt)
            xt = self.convs2[idx](xt)
            x = xt + x
        return x


class CausalConvRNNF0Predictor(nn.Module):
    """Causal F0 predictor matching hift.pt ``f0_predictor.*`` keys."""

    def __init__(self, num_class: int = 1, in_channels: int = 80, cond_channels: int = 512) -> None:
        super().__init__()
        self.num_class = num_class
        self.condnet = nn.Sequential(
            weight_norm(
                CausalConv1d(in_channels, cond_channels, kernel_size=4, causal_type="right")
            ),
            nn.ELU(),
            weight_norm(
                CausalConv1d(cond_channels, cond_channels, kernel_size=3, causal_type="left")
            ),
            nn.ELU(),
            weight_norm(
                CausalConv1d(cond_channels, cond_channels, kernel_size=3, causal_type="left")
            ),
            nn.ELU(),
            weight_norm(
                CausalConv1d(cond_channels, cond_channels, kernel_size=3, causal_type="left")
            ),
            nn.ELU(),
            weight_norm(
                CausalConv1d(cond_channels, cond_channels, kernel_size=3, causal_type="left")
            ),
            nn.ELU(),
        )
        self.classifier = nn.Linear(in_features=cond_channels, out_features=num_class)

    @property
    def first_causal_padding(self) -> int:
        first_conv = self.condnet[0]
        return int(getattr(first_conv, "causal_padding", 3))

    def forward(self, x: torch.Tensor, *, finalize: bool = True) -> torch.Tensor:
        first_conv = self.condnet[0]
        if finalize:
            h = first_conv(x)
        else:
            pad = self.first_causal_padding
            h = first_conv(x[:, :, :-pad], x[:, :, -pad:])
        for idx in range(1, len(self.condnet)):
            h = self.condnet[idx](h)
        h = h.transpose(1, 2)
        return torch.abs(self.classifier(h).squeeze(-1))


class SineGen2(nn.Module):
    def __init__(
        self,
        samp_rate: int,
        upsample_scale: int,
        harmonic_num: int = 8,
        sine_amp: float = 0.1,
        noise_std: float = 0.003,
        voiced_threshold: float = 10.0,
    ) -> None:
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.dim = harmonic_num + 1
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold
        self.upsample_scale = upsample_scale

        gen = torch.Generator(device="cpu").manual_seed(0)
        rand_ini = torch.rand((1, self.dim), generator=gen)
        rand_ini[:, 0] = 0.0
        self.rand_ini = rand_ini
        self.sine_waves = torch.rand((1, 300 * samp_rate, self.dim), generator=gen)

    def _f02uv(self, f0: torch.Tensor) -> torch.Tensor:
        return (f0 > self.voiced_threshold).to(torch.float32)

    def _f02sine(self, f0_values: torch.Tensor) -> torch.Tensor:
        rad_values = (f0_values / self.sampling_rate) % 1.0
        rad_values = rad_values.clone()
        rad_values[:, 0, :] = rad_values[:, 0, :] + self.rand_ini.to(
            device=rad_values.device, dtype=rad_values.dtype
        )

        down = F.interpolate(
            rad_values.transpose(1, 2), scale_factor=1.0 / self.upsample_scale, mode="linear"
        ).transpose(1, 2)
        phase = torch.cumsum(down, dim=1) * (2.0 * math.pi)
        phase = F.interpolate(
            phase.transpose(1, 2) * self.upsample_scale,
            scale_factor=self.upsample_scale,
            mode="nearest",
        ).transpose(1, 2)
        return torch.sin(phase)

    def forward(self, f0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        harmonics = torch.arange(1, self.harmonic_num + 2, device=f0.device, dtype=f0.dtype).view(
            1, 1, -1
        )
        fn = f0 * harmonics
        sine_waves = self._f02sine(fn) * self.sine_amp
        uv = self._f02uv(f0)
        noise_amp = uv * self.noise_std + (1.0 - uv) * (self.sine_amp / 3.0)
        seq_len = sine_waves.shape[1]
        if seq_len <= self.sine_waves.shape[1]:
            base_noise = self.sine_waves[:, :seq_len].to(
                device=sine_waves.device, dtype=sine_waves.dtype
            )
        else:
            base_noise = torch.rand_like(sine_waves)
        noise = noise_amp * base_noise
        return sine_waves * uv + noise, uv, noise


class SourceModuleHnNSF(nn.Module):
    def __init__(
        self,
        sampling_rate: int,
        upsample_scale: int,
        harmonic_num: int = 8,
        sine_amp: float = 0.1,
        add_noise_std: float = 0.003,
        voiced_threshold: float = 10.0,
    ) -> None:
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = add_noise_std
        self.l_sin_gen = SineGen2(
            samp_rate=sampling_rate,
            upsample_scale=upsample_scale,
            harmonic_num=harmonic_num,
            sine_amp=sine_amp,
            noise_std=add_noise_std,
            voiced_threshold=voiced_threshold,
        )
        self.l_linear = nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = nn.Tanh()
        gen = torch.Generator(device="cpu").manual_seed(0)
        self.uv = torch.rand((1, 300 * sampling_rate, 1), generator=gen)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            sine_wavs, uv, _ = self.l_sin_gen(x)
        sine_merge = self.l_tanh(self.l_linear(sine_wavs))
        seq_len = uv.shape[1]
        if seq_len <= self.uv.shape[1]:
            noise = self.uv[:, :seq_len].to(device=uv.device, dtype=uv.dtype) * (
                self.sine_amp / 3.0
            )
        else:
            noise = torch.rand_like(uv) * (self.sine_amp / 3.0)
        return sine_merge, noise, uv


def normalize_hift_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Strip optional ``generator.`` prefix and migrate legacy weight_norm keys if present."""
    cleaned: dict[str, Any] = {}
    for key, value in state_dict.items():
        norm_key = key.removeprefix("generator.")
        if norm_key.endswith(".weight_g"):
            norm_key = norm_key[: -len(".weight_g")] + ".parametrizations.weight.original0"
        elif norm_key.endswith(".weight_v"):
            norm_key = norm_key[: -len(".weight_v")] + ".parametrizations.weight.original1"
        cleaned[norm_key] = value
    return cleaned


class CausalHiFTGenerator(nn.Module):
    """CosyVoice 3.0 Causal HiFTNet vocoder matching hift.pt state_dict."""

    stft_window: torch.Tensor

    def __init__(self, config: HiFTConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or HiFTConfig()
        self.out_channels = 1
        self.nb_harmonics = self.cfg.nb_harmonics
        self.sampling_rate = self.cfg.sampling_rate
        self.istft_n_fft = self.cfg.istft_n_fft
        self.istft_hop_len = self.cfg.istft_hop_len
        self.lrelu_slope = self.cfg.lrelu_slope
        self.audio_limit = self.cfg.audio_limit
        self.conv_pre_look_right = self.cfg.conv_pre_look_right

        self.upsample_rates = list(self.cfg.upsample_rates)
        self.num_kernels = len(self.cfg.resblock_kernel_sizes)
        self.num_upsamples = len(self.upsample_rates)
        upsample_prod = int(math.prod(self.upsample_rates))
        total_upsample = upsample_prod * self.istft_hop_len

        self.m_source = SourceModuleHnNSF(
            sampling_rate=self.cfg.sampling_rate,
            upsample_scale=total_upsample,
            harmonic_num=self.cfg.nb_harmonics,
            sine_amp=self.cfg.nsf_alpha,
            add_noise_std=self.cfg.nsf_sigma,
            voiced_threshold=self.cfg.nsf_voiced_threshold,
        )
        self.f0_upsamp = nn.Upsample(scale_factor=total_upsample)

        self.conv_pre = weight_norm(
            CausalConv1d(
                self.cfg.in_channels,
                self.cfg.base_channels,
                self.cfg.conv_pre_look_right + 1,
                1,
                causal_type="right",
            )
        )

        self.ups = nn.ModuleList()
        for idx, (u, k) in enumerate(
            zip(self.upsample_rates, self.cfg.upsample_kernel_sizes, strict=True)
        ):
            self.ups.append(
                weight_norm(
                    CausalConv1dUpsample(
                        self.cfg.base_channels // (2**idx),
                        self.cfg.base_channels // (2 ** (idx + 1)),
                        k,
                        u,
                    )
                )
            )

        self.source_downs = nn.ModuleList()
        self.source_resblocks = nn.ModuleList()
        downsample_rates = [1, *self.upsample_rates[::-1][:-1]]
        downsample_cum_rates = [int(v) for v in np.cumprod(downsample_rates)][::-1]
        for idx, (u, k, d) in enumerate(
            zip(
                downsample_cum_rates,
                self.cfg.source_resblock_kernel_sizes,
                self.cfg.source_resblock_dilation_sizes,
                strict=True,
            )
        ):
            out_ch = self.cfg.base_channels // (2 ** (idx + 1))
            if u == 1:
                self.source_downs.append(
                    CausalConv1d(self.istft_n_fft + 2, out_ch, 1, 1, causal_type="left")
                )
            else:
                self.source_downs.append(
                    CausalConv1dDownSample(self.istft_n_fft + 2, out_ch, u * 2, u)
                )
            self.source_resblocks.append(ResBlock(out_ch, k, d))

        self.resblocks = nn.ModuleList()
        ch = self.cfg.base_channels
        for idx in range(self.num_upsamples):
            ch = self.cfg.base_channels // (2 ** (idx + 1))
            for k, d in zip(
                self.cfg.resblock_kernel_sizes, self.cfg.resblock_dilation_sizes, strict=True
            ):
                self.resblocks.append(ResBlock(ch, k, d))

        self.conv_post = weight_norm(
            CausalConv1d(ch, self.istft_n_fft + 2, 7, 1, causal_type="left")
        )
        self.reflection_pad = nn.ReflectionPad1d((1, 0))
        window = torch.from_numpy(
            get_window("hann", self.istft_n_fft, fftbins=True).astype(np.float32)
        )
        self.register_buffer("stft_window", window, persistent=False)
        self.f0_predictor = CausalConvRNNF0Predictor(
            num_class=1,
            in_channels=self.cfg.in_channels,
            cond_channels=self.cfg.f0_cond_channels,
        )

    def prepare_for_inference(self, device: torch.device) -> None:
        """Move vocoder to device and lock f0_predictor in float64 once for causal precision."""
        self.to(device=device, dtype=torch.float32)
        self.f0_predictor.to(device=device, dtype=torch.float64)
        self.eval()

    def _stft(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spec = torch.stft(
            x.float(),
            n_fft=self.istft_n_fft,
            hop_length=self.istft_hop_len,
            win_length=self.istft_n_fft,
            window=self.stft_window.to(device=x.device, dtype=torch.float32),
            return_complex=True,
        )
        return spec.real, spec.imag

    def _istft(self, magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        mag = torch.clip(magnitude.float(), max=1e2)
        phase_fp32 = phase.float()
        real = mag * torch.cos(phase_fp32)
        imag = mag * torch.sin(phase_fp32)
        return torch.istft(
            torch.complex(real, imag),
            n_fft=self.istft_n_fft,
            hop_length=self.istft_hop_len,
            win_length=self.istft_n_fft,
            window=self.stft_window.to(device=mag.device, dtype=torch.float32),
        )

    def decode(self, x: torch.Tensor, s: torch.Tensor, *, finalize: bool = True) -> torch.Tensor:
        s_real, s_imag = self._stft(s.squeeze(1))
        upsample_prod = int(math.prod(self.upsample_rates))
        if finalize:
            h = self.conv_pre(x)
        else:
            h = self.conv_pre(
                x[:, :, : -self.conv_pre_look_right],
                x[:, :, -self.conv_pre_look_right :],
            )
            trim = upsample_prod * self.conv_pre_look_right
            s_real = s_real[:, :, :-trim]
            s_imag = s_imag[:, :, :-trim]
        s_stft = torch.cat([s_real, s_imag], dim=1).to(h.dtype)

        for idx in range(self.num_upsamples):
            h = F.leaky_relu(h, self.lrelu_slope)
            h = self.ups[idx](h)
            if idx == self.num_upsamples - 1:
                h = self.reflection_pad(h)

            si = self.source_resblocks[idx](self.source_downs[idx](s_stft))
            h = h + si

            acc: torch.Tensor | None = None
            for k_idx in range(self.num_kernels):
                block_out = self.resblocks[idx * self.num_kernels + k_idx](h)
                acc = block_out if acc is None else acc + block_out
            assert acc is not None
            h = acc / self.num_kernels

        h = F.leaky_relu(h)
        h = self.conv_post(h)
        half = self.istft_n_fft // 2 + 1
        magnitude = torch.exp(h[:, :half, :])
        phase = torch.sin(h[:, half:, :])

        wav = self._istft(magnitude, phase)
        if not finalize:
            wav = wav[:, : -(upsample_prod * self.istft_hop_len)]
        return torch.clamp(wav, -self.audio_limit, self.audio_limit)

    @torch.inference_mode()
    def inference(
        self,
        speech_feat: torch.Tensor,
        *,
        finalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feat_fp32 = speech_feat.float()
        f0_dtype = next(self.f0_predictor.parameters()).dtype
        f0 = self.f0_predictor(feat_fp32.to(f0_dtype), finalize=finalize).to(feat_fp32.dtype)
        source = self.f0_upsamp(f0[:, None]).transpose(1, 2)
        source, _, _ = self.m_source(source)
        source = source.transpose(1, 2)

        if finalize:
            wav = self.decode(feat_fp32, source, finalize=True)
        else:
            pad = self.f0_predictor.first_causal_padding
            wav = self.decode(feat_fp32[:, :, :-pad], source, finalize=False)
        return wav, source
