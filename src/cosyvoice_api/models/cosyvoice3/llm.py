"""CosyVoice 3.0 Qwen2 autoregressive speech-token language model (Transformers 5.x compatible).

Fixes upstream issue #1953 (frozen attention mask width on transformers >= 4.53 / 5.x)
and replaces legacy tuple-cache indexing in bi-streaming with DynamicCache.get_seq_length().
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from cosyvoice_api.models.cosyvoice3.config import LLMConfig
from cosyvoice_api.models.cosyvoice3.sampling import sample_speech_token

logger = logging.getLogger(__name__)


def _cache_seq_len(cache: Any | None) -> int:
    """Return the number of cached KV tokens for Transformers 5.x Cache or legacy tuple caches."""
    if cache is None:
        return 0
    get_seq_length = getattr(cache, "get_seq_length", None)
    if callable(get_seq_length):
        return int(get_seq_length())
    if isinstance(cache, (tuple, list)) and cache:
        return int(cache[0][0].shape[-2])
    return 0


class Qwen2Encoder(nn.Module):
    """Wraps Qwen2ForCausalLM preserving exact CosyVoice 3.0 state_dict keys (``llm.model.*``)."""

    def __init__(
        self,
        pretrain_path: str | Path | None = None,
        *,
        config: Qwen2Config | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if pretrain_path is not None:
            # CosyVoice 3.0 loads 100% of Qwen2 weights from llm.rl.pt / llm.pt, so instantiate
            # directly from CosyVoice-BlankEN/config.json without reading unused model.safetensors.
            loaded_config = Qwen2Config.from_pretrained(str(pretrain_path))
            self.model: Qwen2ForCausalLM = Qwen2ForCausalLM(loaded_config)
            if dtype is not None:
                self.model.to(dtype=dtype)
        elif config is not None:
            self.model = Qwen2ForCausalLM(config)
        else:
            raise ValueError("Either pretrain_path or config must be provided.")
        self._fp32_inv_freq: torch.Tensor = (
            self.model.model.rotary_emb.inv_freq.detach().float().clone()
        )

    def preserve_fp32_rotary(self) -> None:
        """Restore Qwen2 rotary inv_freq buffers to float32 after casting weights to bf16/fp16."""
        rotary = self.model.model.rotary_emb
        target_device = rotary.inv_freq.device
        fp32_freq = self._fp32_inv_freq.to(device=target_device, dtype=torch.float32)
        rotary.inv_freq.data = fp32_freq
        if hasattr(rotary, "original_inv_freq") and isinstance(
            rotary.original_inv_freq, torch.Tensor
        ):
            rotary.original_inv_freq = fp32_freq.clone()

    def embed_text(self, text_tokens: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.model.model.embed_tokens(text_tokens)
        return out

    @torch.inference_mode()
    def forward_one_step(
        self,
        xs: torch.Tensor,
        cache: Any | None = None,
    ) -> tuple[torch.Tensor, Any]:
        """Run one prefill or autoregressive decode step with full-width attention mask.

        Invokes the underlying ``Qwen2Model`` (``self.model.model``) directly to avoid
        evaluating the unused 151k-vocab text ``lm_head`` projection at every speech token step.
        """
        past_len = _cache_seq_len(cache)
        seq_len = xs.shape[1]
        total_len = past_len + seq_len

        attention_mask = torch.ones((xs.shape[0], total_len), dtype=torch.bool, device=xs.device)
        cache_position = torch.arange(past_len, total_len, dtype=torch.long, device=xs.device)

        outputs = self.model.model(
            inputs_embeds=xs,
            attention_mask=attention_mask,
            cache_position=cache_position,
            cache=cache,
            use_cache=True,
            return_dict=True,
        )
        return outputs.last_hidden_state, outputs.cache


class CosyVoice3LM(nn.Module):
    """Pure-inference CosyVoice 3.0 speech-token language model.

    Parameter layout matches ``llm.pt`` and ``llm.rl.pt`` from
    ``FunAudioLLM/Fun-CosyVoice3-0.5B-2512``:
    - ``llm.model.*``
    - ``llm_decoder.weight``
    - ``speech_embedding.weight``
    """

    def __init__(
        self,
        llm: Qwen2Encoder,
        config: LLMConfig | None = None,
        *,
        end_of_prompt_id: int = 151646,
    ) -> None:
        super().__init__()
        self.cfg = config or LLMConfig()
        self.llm_input_size = self.cfg.input_size
        self.llm_output_size = self.cfg.output_size
        self.speech_token_size = self.cfg.speech_token_size
        self.extended_vocab_size = self.cfg.speech_token_size + self.cfg.extended_token_pad

        self.sos = self.speech_token_size + 0
        self.eos_token = self.speech_token_size + 1
        self.task_id = self.speech_token_size + 2
        self.fill_token = self.speech_token_size + 3
        self.stop_token_ids: tuple[int, ...] = tuple(
            self.speech_token_size + idx for idx in range(self.cfg.extended_token_pad)
        )
        self.stop_token_set: frozenset[int] = frozenset(self.stop_token_ids)
        self.mix_ratio = self.cfg.mix_ratio
        self.end_of_prompt_id = end_of_prompt_id

        self.llm = llm
        self.llm_decoder = nn.Linear(self.llm_output_size, self.extended_vocab_size, bias=False)
        self.speech_embedding = nn.Embedding(self.extended_vocab_size, self.llm_input_size)

    def _sample(
        self,
        hidden_last: torch.Tensor,
        decoded_tokens: list[int],
        *,
        ignore_eos: bool,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> int:
        logits = self.llm_decoder(hidden_last).float()
        log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)
        return sample_speech_token(
            log_probs,
            decoded_tokens,
            ignore_eos=ignore_eos,
            stop_token_ids=self.stop_token_ids,
            top_p=self.cfg.top_p if top_p is None else top_p,
            top_k=self.cfg.top_k if top_k is None else top_k,
            win_size=self.cfg.ras_win_size,
            tau_r=self.cfg.ras_tau_r,
        )

    @torch.inference_mode()
    def inference(
        self,
        text: torch.Tensor,
        text_len: torch.Tensor,
        prompt_text: torch.Tensor,
        prompt_text_len: torch.Tensor,
        prompt_speech_token: torch.Tensor,
        prompt_speech_token_len: torch.Tensor,
        *,
        top_k: int | None = None,
        top_p: float | None = None,
        max_token_text_ratio: float | None = None,
        min_token_text_ratio: float | None = None,
        stop_event: Any | None = None,
    ) -> Iterator[int]:
        """Generate speech token IDs autoregressively from full target text."""
        device = text.device
        combined_text = torch.cat([prompt_text, text], dim=1)
        if not bool((combined_text == self.end_of_prompt_id).any().item()):
            raise ValueError(
                f"Expected <|endofprompt|> (id={self.end_of_prompt_id}) in CosyVoice3 "
                "text or prompt_text."
            )

        text_emb = self.llm.embed_text(combined_text)
        sos_emb = self.speech_embedding.weight[self.sos].reshape(1, 1, -1).to(text_emb.dtype)
        task_id_emb = (
            self.speech_embedding.weight[self.task_id].reshape(1, 1, -1).to(text_emb.dtype)
        )

        if int(prompt_speech_token_len.item()) > 0:
            prompt_speech_emb = self.speech_embedding(prompt_speech_token).to(text_emb.dtype)
        else:
            prompt_speech_emb = torch.zeros(
                1, 0, self.llm_input_size, dtype=text_emb.dtype, device=device
            )

        lm_input = torch.cat([sos_emb, text_emb, task_id_emb, prompt_speech_emb], dim=1)

        target_text_len = int(text_len.item())
        min_ratio = (
            self.cfg.min_token_text_ratio if min_token_text_ratio is None else min_token_text_ratio
        )
        max_ratio = (
            self.cfg.max_token_text_ratio if max_token_text_ratio is None else max_token_text_ratio
        )
        min_len = int(target_text_len * min_ratio)
        max_len = max(int(target_text_len * max_ratio), 1)

        out_tokens: list[int] = []
        cache: Any | None = None
        for step in range(max_len):
            if stop_event is not None and stop_event.is_set():
                break
            hidden, cache = self.llm.forward_one_step(lm_input, cache=cache)
            token_id = self._sample(
                hidden[:, -1],
                out_tokens,
                ignore_eos=step < min_len,
                top_k=top_k,
                top_p=top_p,
            )
            if token_id in self.stop_token_set:
                break
            yield token_id
            out_tokens.append(token_id)
            lm_input = self.speech_embedding.weight[token_id].reshape(1, 1, -1).to(text_emb.dtype)

    @torch.inference_mode()
    def inference_bistream(
        self,
        text_tokens_iter: Iterator[torch.Tensor],
        prompt_text: torch.Tensor,
        prompt_speech_token: torch.Tensor,
        *,
        top_k: int | None = None,
        top_p: float | None = None,
        max_tokens: int = 4096,
        stop_event: Any | None = None,
    ) -> Iterator[int]:
        """Bidirectional streaming inference: incremental text tensors -> speech token stream."""
        device = prompt_text.device
        embed_dtype = self.speech_embedding.weight.dtype
        sos_emb = self.speech_embedding.weight[self.sos].reshape(1, 1, -1)
        task_id_emb = self.speech_embedding.weight[self.task_id].reshape(1, 1, -1)

        if prompt_speech_token.shape[1] > 0:
            prompt_speech_emb = self.speech_embedding(prompt_speech_token)
        else:
            prompt_speech_emb = torch.zeros(
                1, 0, self.llm_input_size, dtype=embed_dtype, device=device
            )

        prompt_list = prompt_text.flatten().tolist()
        if self.end_of_prompt_id not in prompt_list:
            raise ValueError(
                f"Expected <|endofprompt|> (id={self.end_of_prompt_id}) in CosyVoice3 "
                "bistream prompt_text."
            )
        eop_index = prompt_list.index(self.end_of_prompt_id)

        prefix_emb = self.llm.embed_text(prompt_text[:, : eop_index + 1]).to(embed_dtype)
        lm_input = torch.cat([sos_emb, prefix_emb], dim=1)
        remaining_prompt_text = prompt_text[:, eop_index + 1 :]
        text_cache = (
            self.llm.embed_text(remaining_prompt_text).to(embed_dtype)
            if remaining_prompt_text.shape[1] > 0
            else torch.zeros(1, 0, self.llm_input_size, dtype=embed_dtype, device=device)
        )

        text_ratio, speech_ratio = self.mix_ratio
        next_fill_index = (
            (prompt_speech_token.shape[1] // speech_ratio) + 1
        ) * speech_ratio - prompt_speech_token.shape[1]

        out_tokens: list[int] = []
        cache: Any | None = None
        empty_input = torch.zeros((1, 0, self.llm_input_size), dtype=embed_dtype, device=device)

        for text_chunk in text_tokens_iter:
            if stop_event is not None and stop_event.is_set():
                return
            if text_chunk.numel() == 0:
                continue
            chunk_emb = self.llm.embed_text(text_chunk.to(device)).to(embed_dtype)
            text_cache = torch.cat([text_cache, chunk_emb], dim=1)

            while prompt_speech_emb.size(1) > 0:
                if text_cache.size(1) >= text_ratio:
                    lm_text = text_cache[:, :text_ratio]
                    lm_speech = prompt_speech_emb[:, :speech_ratio]
                    lm_input = torch.cat([lm_input, lm_text, lm_speech], dim=1)
                    text_cache = text_cache[:, text_ratio:]
                    prompt_speech_emb = prompt_speech_emb[:, speech_ratio:]
                else:
                    break

            # Consume all full text_ratio slices available in this delta instead of stalling.
            while prompt_speech_emb.size(1) == 0 and len(out_tokens) < max_tokens:
                need_text = (bool(out_tokens) and out_tokens[-1] == self.fill_token) or (
                    not out_tokens and lm_input.size(1) == prefix_emb.size(1) + 1
                )
                if need_text:
                    if text_cache.size(1) >= text_ratio:
                        lm_text = text_cache[:, :text_ratio]
                        if out_tokens and out_tokens[-1] == self.fill_token:
                            lm_input = lm_text
                        else:
                            lm_input = torch.cat([lm_input, lm_text], dim=1)
                        text_cache = text_cache[:, text_ratio:]
                    else:
                        break

                hit_stop = False
                while len(out_tokens) < max_tokens:
                    if stop_event is not None and stop_event.is_set():
                        return
                    hidden, cache = self.llm.forward_one_step(lm_input, cache=cache)
                    if next_fill_index != -1 and len(out_tokens) == next_fill_index:
                        token_id = self.fill_token
                        next_fill_index += speech_ratio + 1
                    else:
                        # Exclude all stop tokens except fill_token while streaming text in.
                        non_fill_stops = [t for t in self.stop_token_ids if t != self.fill_token]
                        logits = self.llm_decoder(hidden[:, -1]).float()
                        log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)
                        token_id = sample_speech_token(
                            log_probs,
                            out_tokens,
                            ignore_eos=True,
                            stop_token_ids=non_fill_stops,
                            top_p=self.cfg.top_p if top_p is None else top_p,
                            top_k=self.cfg.top_k if top_k is None else top_k,
                            win_size=self.cfg.ras_win_size,
                            tau_r=self.cfg.ras_tau_r,
                        )
                    if token_id == self.fill_token:
                        next_fill_index = len(out_tokens) + speech_ratio + 1
                        out_tokens.append(token_id)
                        # lm_input was just ingested into cache; clear before finalization.
                        lm_input = empty_input
                        break
                    if token_id >= self.speech_token_size:
                        lm_input = empty_input
                        hit_stop = True
                        break
                    out_tokens.append(token_id)
                    yield token_id
                    lm_input = self.speech_embedding.weight[token_id].reshape(1, 1, -1)

                if hit_stop:
                    break

        # Finalize after input text stream completes
        final_parts = [lm_input] if lm_input.size(1) > 0 else []
        if text_cache.size(1) > 0:
            final_parts.append(text_cache)
        final_parts.append(task_id_emb)
        if prompt_speech_emb.size(1) > 0:
            final_parts.append(prompt_speech_emb)
        lm_input = torch.cat(final_parts, dim=1)

        while len(out_tokens) < max_tokens:
            if stop_event is not None and stop_event.is_set():
                return
            hidden, cache = self.llm.forward_one_step(lm_input, cache=cache)
            token_id = self._sample(
                hidden[:, -1],
                out_tokens,
                ignore_eos=False,
                top_k=top_k,
                top_p=top_p,
            )
            if token_id in self.stop_token_set:
                break
            out_tokens.append(token_id)
            yield token_id
            lm_input = self.speech_embedding.weight[token_id].reshape(1, 1, -1)
