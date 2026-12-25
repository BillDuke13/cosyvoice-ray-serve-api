"""Pure-PyTorch acoustic feature extractors for CosyVoice 3.0.

Replaces openai-whisper, matcha-tts, and torchaudio.compliance.kaldi with cached,
pure-PyTorch / librosa implementations verified for numerical parity.
"""

from __future__ import annotations

import math
from functools import lru_cache

import librosa
import numpy as np
import torch
import torch.nn.functional as F

WHISPER_SAMPLE_RATE = 16000
WHISPER_N_FFT = 400
WHISPER_HOP_LENGTH = 160
WHISPER_N_MELS = 128

FLOW_SAMPLE_RATE = 24000
FLOW_N_FFT = 1920
FLOW_HOP_SIZE = 480
FLOW_WIN_SIZE = 1920
FLOW_NUM_MELS = 80

KALDI_SAMPLE_RATE = 16000
KALDI_NUM_MEL_BINS = 80
KALDI_FRAME_LENGTH_MS = 25.0
KALDI_FRAME_SHIFT_MS = 10.0
KALDI_PREEMPH_COEFF = 0.97
KALDI_LOW_FREQ = 20.0


@lru_cache(maxsize=8)
def _whisper_mel_filters_cpu(n_mels: int = WHISPER_N_MELS) -> torch.Tensor:
    filters = librosa.filters.mel(
        sr=WHISPER_SAMPLE_RATE,
        n_fft=WHISPER_N_FFT,
        n_mels=n_mels,
    )
    return torch.from_numpy(filters.astype(np.float32))


@lru_cache(maxsize=8)
def _flow_mel_filters_cpu(
    sampling_rate: int = FLOW_SAMPLE_RATE,
    n_fft: int = FLOW_N_FFT,
    num_mels: int = FLOW_NUM_MELS,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> torch.Tensor:
    filters = librosa.filters.mel(
        sr=sampling_rate,
        n_fft=n_fft,
        n_mels=num_mels,
        fmin=fmin,
        fmax=fmax,
    )
    return torch.from_numpy(filters.astype(np.float32))


def _hz_to_kaldi_mel(freq_hz: float | torch.Tensor) -> torch.Tensor:
    tensor = (
        freq_hz if isinstance(freq_hz, torch.Tensor) else torch.tensor(freq_hz, dtype=torch.float32)
    )
    return 1127.0 * torch.log1p(tensor / 700.0)


@lru_cache(maxsize=8)
def _kaldi_mel_banks_cpu(
    num_bins: int = KALDI_NUM_MEL_BINS,
    window_length_padded: int = 512,
    sample_freq: float = float(KALDI_SAMPLE_RATE),
    low_freq: float = KALDI_LOW_FREQ,
    high_freq: float = 0.0,
) -> torch.Tensor:
    """Build Kaldi-compatible triangular Mel filterbank matrix of shape (num_fft_bins, num_bins)."""
    num_fft_bins = window_length_padded // 2
    nyquist = 0.5 * sample_freq
    resolved_high = nyquist + high_freq if high_freq <= 0.0 else high_freq

    fft_bin_width = sample_freq / window_length_padded
    mel_low = float(_hz_to_kaldi_mel(low_freq))
    mel_high = float(_hz_to_kaldi_mel(resolved_high))
    mel_freq_delta = (mel_high - mel_low) / (num_bins + 1)

    bins = torch.arange(num_bins, dtype=torch.float32).unsqueeze(1)  # (num_bins, 1)
    left_mel = mel_low + bins * mel_freq_delta
    center_mel = mel_low + (bins + 1.0) * mel_freq_delta
    right_mel = mel_low + (bins + 2.0) * mel_freq_delta

    # FFT bin frequencies [0 .. num_fft_bins - 1] matching torchaudio.compliance.kaldi
    fft_freqs = torch.arange(num_fft_bins, dtype=torch.float32) * fft_bin_width
    mel = _hz_to_kaldi_mel(fft_freqs).unsqueeze(0)  # (1, num_fft_bins)

    up_slope = (mel - left_mel) / (center_mel - left_mel)
    down_slope = (right_mel - mel) / (right_mel - center_mel)
    fb = torch.clamp(torch.minimum(up_slope, down_slope), min=0.0)
    # Pad one zero column for the Nyquist bin to match rfft output length (padded // 2 + 1)
    fb = F.pad(fb, (0, 1), mode="constant", value=0.0)
    return fb.transpose(0, 1).contiguous()  # (num_fft_bins + 1, num_bins)


def _as_mono_1d(waveform: torch.Tensor) -> torch.Tensor:
    wav = waveform.float()
    if wav.ndim == 2:
        wav = wav.mean(dim=0) if wav.shape[0] > 1 else wav.squeeze(0)
    elif wav.ndim != 1:
        raise ValueError(f"Expected 1D or 2D waveform, got shape {tuple(wav.shape)}.")
    return wav


def extract_whisper_log_mel(
    waveform_16k: torch.Tensor,
    *,
    n_mels: int = WHISPER_N_MELS,
) -> torch.Tensor:
    """Compute Whisper-compatible 128-mel log spectrogram for speech_tokenizer_v3.onnx.

    Returns shape ``(1, n_mels, frames)`` float32.
    """
    wav = _as_mono_1d(waveform_16k)
    window = torch.hann_window(WHISPER_N_FFT, device=wav.device, dtype=torch.float32)
    stft = torch.stft(
        wav,
        n_fft=WHISPER_N_FFT,
        hop_length=WHISPER_HOP_LENGTH,
        window=window,
        return_complex=True,
    )
    magnitudes = stft[..., :-1].abs().pow(2)
    filters = _whisper_mel_filters_cpu(n_mels).to(device=wav.device, dtype=torch.float32)
    mel_spec = filters @ magnitudes
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.unsqueeze(0)


def extract_flow_mel(
    waveform_24k: torch.Tensor,
    *,
    sampling_rate: int = FLOW_SAMPLE_RATE,
    n_fft: int = FLOW_N_FFT,
    hop_size: int = FLOW_HOP_SIZE,
    win_size: int = FLOW_WIN_SIZE,
    num_mels: int = FLOW_NUM_MELS,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> torch.Tensor:
    """Compute Matcha-compatible 80-mel log spectrogram for CosyVoice 3.0 flow conditioning.

    Returns shape ``(1, num_mels, frames)`` float32.
    """
    wav = _as_mono_1d(waveform_24k).unsqueeze(0)  # (1, T)
    pad = (n_fft - hop_size) // 2
    wav_padded = F.pad(wav.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    window = torch.hann_window(win_size, device=wav.device, dtype=torch.float32)
    spec_complex = torch.stft(
        wav_padded,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=window,
        center=False,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    spec_mag = torch.sqrt(spec_complex.real.pow(2) + spec_complex.imag.pow(2) + 1e-9)
    mel_basis = _flow_mel_filters_cpu(
        sampling_rate=sampling_rate,
        n_fft=n_fft,
        num_mels=num_mels,
        fmin=fmin,
        fmax=fmax,
    ).to(device=wav.device, dtype=torch.float32)
    mel = torch.matmul(mel_basis, spec_mag)
    return torch.log(torch.clamp(mel, min=1e-5))


def extract_kaldi_fbank(
    waveform_16k: torch.Tensor,
    *,
    num_mel_bins: int = KALDI_NUM_MEL_BINS,
    sample_frequency: int = KALDI_SAMPLE_RATE,
    frame_length_ms: float = KALDI_FRAME_LENGTH_MS,
    frame_shift_ms: float = KALDI_FRAME_SHIFT_MS,
    preemphasis_coefficient: float = KALDI_PREEMPH_COEFF,
    low_freq: float = KALDI_LOW_FREQ,
    high_freq: float = 0.0,
) -> torch.Tensor:
    """Compute Kaldi-compatible log filterbank features for campplus.onnx.

    Matches ``torchaudio.compliance.kaldi.fbank(..., num_mel_bins=80, dither=0,
    sample_frequency=16000)`` with Povey windowing, DC offset removal, and 0.97 preemphasis.

    Returns shape ``(num_frames, num_mel_bins)`` float32.
    """
    wav = _as_mono_1d(waveform_16k)
    window_size = int(sample_frequency * frame_length_ms * 0.001)
    window_shift = int(sample_frequency * frame_shift_ms * 0.001)
    if wav.numel() < window_size:
        raise ValueError(
            f"Reference audio too short ({wav.numel()} samples < {window_size} frame samples)."
        )

    num_frames = 1 + (wav.numel() - window_size) // window_shift
    # Unfold into (num_frames, window_size)
    frames = wav.unfold(0, window_size, window_shift)[:num_frames].clone()

    # Remove per-frame DC offset
    frames = frames - frames.mean(dim=1, keepdim=True)

    # Kaldi pre-emphasis
    if preemphasis_coefficient != 0.0:
        offset_frames = F.pad(frames.unsqueeze(1), (1, 0), mode="replicate").squeeze(1)
        frames = frames - preemphasis_coefficient * offset_frames[:, :-1]

    # Povey window: hann(periodic=False) ** 0.85
    povey_window = torch.hann_window(
        window_size, periodic=False, device=wav.device, dtype=torch.float32
    ).pow(0.85)
    frames = frames * povey_window.unsqueeze(0)

    # Next power of two FFT size
    padded_window_size = 1 << (window_size - 1).bit_length()
    if padded_window_size > window_size:
        frames = F.pad(frames, (0, padded_window_size - window_size), mode="constant", value=0.0)

    spectrum = torch.fft.rfft(frames, n=padded_window_size, dim=1)
    power_spectrum = spectrum.real.pow(2) + spectrum.imag.pow(2)

    mel_banks = _kaldi_mel_banks_cpu(
        num_bins=num_mel_bins,
        window_length_padded=padded_window_size,
        sample_freq=float(sample_frequency),
        low_freq=low_freq,
        high_freq=high_freq,
    ).to(device=wav.device, dtype=torch.float32)

    mel_energies = power_spectrum @ mel_banks
    eps = torch.finfo(torch.float32).eps
    return torch.log(torch.clamp(mel_energies, min=eps))


def pad_to_multiple(length: int, multiple: int) -> int:
    """Return smallest non-negative padding needed to make length divisible by multiple."""
    return int(math.ceil(length / multiple) * multiple - length)
