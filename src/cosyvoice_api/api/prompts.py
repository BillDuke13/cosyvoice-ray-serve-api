"""CosyVoice 3.0 prompt formatting helpers."""

from __future__ import annotations

END_OF_PROMPT = "<|endofprompt|>"
SYSTEM_PROMPT = "You are a helpful assistant."


def format_prompt_text(text: str) -> str:
    """Wrap plain text with CosyVoice 3.0's system prompt and ``<|endofprompt|>`` marker."""
    cleaned = text.strip()
    if END_OF_PROMPT in cleaned:
        return cleaned
    return f"{SYSTEM_PROMPT}{END_OF_PROMPT}{cleaned}"


def format_instruction(instruction: str) -> str:
    """Wrap a natural-language style/dialect/emotion instruction in CosyVoice 3.0 format."""
    cleaned = instruction.strip()
    if END_OF_PROMPT in cleaned:
        return cleaned
    return f"{SYSTEM_PROMPT} {cleaned}{END_OF_PROMPT}"


def format_bistream_prompt(
    *,
    reference_text: str | None = None,
    instruction: str | None = None,
) -> str:
    """Format the initial prompt header required by CosyVoice3LM.inference_bistream."""
    if instruction and instruction.strip():
        return format_instruction(instruction)
    if reference_text and reference_text.strip():
        return format_prompt_text(reference_text)
    return f"{SYSTEM_PROMPT}{END_OF_PROMPT}"
