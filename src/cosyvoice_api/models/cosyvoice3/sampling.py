"""Vectorized Repetition-Aware Sampling (RAS) and nucleus sampling for CosyVoice 3.0."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def nucleus_sampling(
    log_probs: torch.Tensor,
    *,
    top_p: float = 0.8,
    top_k: int = 25,
) -> int:
    """Vectorized top-p + top-k sampling matching CosyVoice 3.0 semantics without Python loops."""
    probs = torch.softmax(log_probs, dim=-1)
    k = min(top_k, probs.numel())
    top_vals, top_idx = torch.topk(probs, k=k, largest=True, sorted=True)

    # Keep all tokens whose *preceding* cumulative probability is strictly < top_p,
    # guaranteeing at least 1 token is always retained.
    cum_probs = torch.cumsum(top_vals, dim=-1)
    shifted_cum = torch.cat(
        (torch.zeros(1, device=top_vals.device, dtype=top_vals.dtype), cum_probs[:-1])
    )
    keep_mask = shifted_cum < top_p
    keep_mask[0] = True

    filtered_probs = top_vals.masked_fill(~keep_mask, 0.0)
    sampled_pos = int(torch.multinomial(filtered_probs, num_samples=1, replacement=True).item())
    return int(top_idx[sampled_pos].item())


def ras_sampling(
    log_probs: torch.Tensor,
    decoded_tokens: Sequence[int],
    *,
    top_p: float = 0.8,
    top_k: int = 25,
    win_size: int = 10,
    tau_r: float = 0.1,
) -> int:
    """Repetition-Aware Sampling (VALL-E 2 / CosyVoice 3.0)."""
    token_id = nucleus_sampling(log_probs, top_p=top_p, top_k=top_k)
    if win_size > 0 and decoded_tokens:
        window = decoded_tokens[-win_size:]
        rep_count = sum(1 for tok in window if tok == token_id)
        if rep_count >= win_size * tau_r:
            masked_scores = log_probs.clone()
            masked_scores[token_id] = float("-inf")
            fallback_probs = torch.softmax(masked_scores, dim=-1)
            if torch.isfinite(fallback_probs).all() and fallback_probs.sum() > 0:
                token_id = int(
                    torch.multinomial(fallback_probs, num_samples=1, replacement=True).item()
                )
    return token_id


def sample_speech_token(
    log_probs: torch.Tensor,
    decoded_tokens: Sequence[int],
    *,
    ignore_eos: bool,
    stop_token_ids: Sequence[int],
    top_p: float = 0.8,
    top_k: int = 25,
    win_size: int = 10,
    tau_r: float = 0.1,
) -> int:
    """Mask stop tokens when below min_len and draw the next speech token via RAS."""
    scores = log_probs
    if ignore_eos and stop_token_ids:
        scores = log_probs.clone()
        stop_idx = torch.tensor(stop_token_ids, dtype=torch.long, device=scores.device)
        scores.index_fill_(0, stop_idx, float("-inf"))
    return ras_sampling(
        scores,
        decoded_tokens,
        top_p=top_p,
        top_k=top_k,
        win_size=win_size,
        tau_r=tau_r,
    )
