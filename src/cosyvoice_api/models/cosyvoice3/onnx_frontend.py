"""ONNX Runtime 1.32 sessions for CosyVoice 3.0 S3Tokenizer and CAM++ speaker encoder."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from cosyvoice_api.models.cosyvoice3.features import (
    extract_flow_mel,
    extract_kaldi_fbank,
    extract_whisper_log_mel,
)

logger = logging.getLogger(__name__)


def _create_session(
    model_path: Path,
    *,
    prefer_cuda: bool,
    cuda_device_id: int = 0,
) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 1

    available = set(ort.get_available_providers())
    providers: list[str | tuple[str, dict[str, Any]]] = []
    use_cuda = prefer_cuda and "CUDAExecutionProvider" in available
    if use_cuda:
        providers.append(("CUDAExecutionProvider", {"device_id": cuda_device_id}))
    providers.append("CPUExecutionProvider")

    try:
        return ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    except Exception as exc:
        if use_cuda:
            logger.warning(
                "ONNX Runtime CUDA provider failed for %s (%s); falling back to CPU.",
                model_path.name,
                exc,
            )
            return ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        raise


class CosyVoice3OnnxFrontend:
    """Extracts speech tokens (speech_tokenizer_v3.onnx), speaker embeddings (campplus.onnx),
    and 24 kHz Flow Mel spectrograms from pre-decoded reference waveforms.
    """

    def __init__(
        self,
        *,
        campplus_path: Path,
        speech_tokenizer_path: Path,
        use_cuda: bool = False,
        cuda_device_id: int = 0,
    ) -> None:
        self._campplus = _create_session(campplus_path, prefer_cuda=False)
        self._speech_tokenizer = _create_session(
            speech_tokenizer_path,
            prefer_cuda=use_cuda,
            cuda_device_id=cuda_device_id,
        )
        self._campplus_input_name: str = self._campplus.get_inputs()[0].name
        st_inputs = self._speech_tokenizer.get_inputs()
        self._st_feat_name: str = st_inputs[0].name
        self._st_len_name: str = st_inputs[1].name

    def extract_speech_token(self, waveform_16k: torch.Tensor) -> torch.Tensor:
        """Extract discrete speech tokens ``(1, T_tok)`` int32 from 16 kHz mono audio (<= 30s)."""
        duration_s = waveform_16k.shape[-1] / 16000.0
        if duration_s > 30.0 + 1e-3:
            raise ValueError(
                f"Reference audio duration ({duration_s:.2f}s) exceeds CosyVoice 3.0 30s limit."
            )
        whisper_mel = extract_whisper_log_mel(waveform_16k)
        outputs: list[Any] = self._speech_tokenizer.run(
            None,
            {
                self._st_feat_name: whisper_mel.detach().cpu().numpy(),
                self._st_len_name: np.array([whisper_mel.shape[2]], dtype=np.int32),
            },
        )
        tokens = np.asarray(outputs[0], dtype=np.int32).reshape(1, -1)
        return torch.from_numpy(tokens)

    def extract_speaker_embedding(self, waveform_16k: torch.Tensor) -> torch.Tensor:
        """Extract 192-dim CAM++ speaker embedding ``(1, 192)`` float32 from 16 kHz mono audio."""
        fbank = extract_kaldi_fbank(waveform_16k)
        fbank = fbank - fbank.mean(dim=0, keepdim=True)
        outputs: list[Any] = self._campplus.run(
            None,
            {self._campplus_input_name: fbank.unsqueeze(0).detach().cpu().numpy()},
        )
        emb = np.asarray(outputs[0], dtype=np.float32).reshape(1, -1)
        return torch.from_numpy(emb)

    def extract_flow_mel_feat(self, waveform_24k: torch.Tensor) -> torch.Tensor:
        """Extract 80-mel spectrogram ``(1, T_mel, 80)`` float32 from 24 kHz mono audio."""
        mel = extract_flow_mel(waveform_24k)  # (1, 80, T)
        return mel.transpose(1, 2).contiguous()

    def extract_aligned_conditioning(
        self,
        waveform_16k: torch.Tensor,
        waveform_24k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract length-aligned ``(speech_token, speech_feat, speaker_embedding)`` on CPU.

        Enforces CosyVoice 3.0's 2:1 mel-to-token alignment (``speech_feat_len == 2 * token_len``).
        """
        speech_token = self.extract_speech_token(waveform_16k)
        speech_feat = self.extract_flow_mel_feat(waveform_24k)
        token_len = min(speech_feat.shape[1] // 2, speech_token.shape[1])
        speech_feat = speech_feat[:, : 2 * token_len, :].contiguous()
        speech_token = speech_token[:, :token_len].contiguous()
        embedding = self.extract_speaker_embedding(waveform_16k)
        return speech_token, speech_feat, embedding
