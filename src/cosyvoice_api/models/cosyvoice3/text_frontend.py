"""Text normalization and sentence chunking frontend for CosyVoice 3.0."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

import inflect
import regex

logger = logging.getLogger(__name__)

_CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]+")
_TRAILING_ZH_COMMA_RE = re.compile(r"[，,、]+$")
_ONLY_PUNCTUATION_RE = regex.compile(r"^[\p{P}\p{S}]*$")


def contains_chinese(text: str) -> bool:
    return bool(_CHINESE_CHAR_RE.search(text))


def replace_corner_mark(text: str) -> str:
    return text.replace("²", "平方").replace("³", "立方")


def remove_brackets(text: str) -> str:
    return (
        text.replace("（", "")
        .replace("）", "")
        .replace("【", "")
        .replace("】", "")
        .replace("`", "")
        .replace("——", " ")
    )


def replace_blank_between_cjk(text: str) -> str:
    """Remove spaces except those strictly separating two non-space ASCII characters."""
    out: list[str] = []
    last_idx = len(text) - 1
    for idx, ch in enumerate(text):
        if ch == " ":
            if (
                0 < idx < last_idx
                and text[idx - 1].isascii()
                and text[idx - 1] != " "
                and text[idx + 1].isascii()
                and text[idx + 1] != " "
            ):
                out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def _safe_number_to_words(digits: str, inflect_engine: inflect.engine) -> str:
    if len(digits) > 18:
        return " ".join(str(inflect_engine.number_to_words(ch)) for ch in digits)
    try:
        return str(inflect_engine.number_to_words(digits))
    except Exception:
        return " ".join(str(inflect_engine.number_to_words(ch)) for ch in digits)


def spell_out_numbers(text: str, inflect_engine: inflect.engine) -> str:
    parts: list[str] = []
    start: int | None = None
    for idx, ch in enumerate(text):
        if ch.isascii() and ch.isdigit():
            if start is None:
                start = idx
        else:
            if start is not None:
                parts.append(_safe_number_to_words(text[start:idx], inflect_engine))
                start = None
            parts.append(ch)
    if start is not None:
        parts.append(_safe_number_to_words(text[start:], inflect_engine))
    return "".join(parts)


def is_only_punctuation(text: str) -> bool:
    return bool(_ONLY_PUNCTUATION_RE.fullmatch(text))


def _split_oversized_segment(
    segment: str,
    *,
    lang: str,
    max_units: int,
    measure: Callable[[str], int],
) -> list[str]:
    if measure(segment) <= max_units:
        return [segment]
    if lang == "zh":
        return [segment[i : i + max_units] for i in range(0, len(segment), max_units)]

    words = segment.split()
    if len(words) <= 1:
        step = max(max_units * 4, 16)
        return [segment[i : i + step] for i in range(0, len(segment), step)]

    chunks: list[str] = []
    buf: list[str] = []
    for word in words:
        candidate = " ".join([*buf, word]) if buf else word
        if buf and measure(candidate) > max_units:
            chunks.append(" ".join(buf))
            buf = [word]
        else:
            buf.append(word)
    if buf:
        chunks.append(" ".join(buf))
    return chunks


def split_paragraph(
    text: str,
    tokenize: Callable[[str], list[int]],
    *,
    lang: str = "zh",
    token_max_n: int = 80,
    token_min_n: int = 60,
    merge_len: int = 20,
    comma_split: bool = False,
) -> list[str]:
    """Split a paragraph into bounded utterances while preserving punctuation."""
    if not text:
        return []

    def _utt_len(segment: str) -> int:
        return len(segment) if lang == "zh" else len(tokenize(segment))

    punctuation = (
        ["。", "？", "！", "；", "：", "、", ".", "?", "!", ";"]
        if lang == "zh"
        else [".", "?", "!", ";", ":"]
    )
    if comma_split:
        punctuation.extend(["，", ","])

    working = text
    if working[-1] not in punctuation:
        working += "。" if lang == "zh" else "."

    start = 0
    raw_utts: list[str] = []
    for idx, ch in enumerate(working):
        if ch in punctuation:
            if idx > start:
                raw_utts.append(working[start:idx] + ch)
            if idx + 1 < len(working) and working[idx + 1] in {'"', "”"}:
                if raw_utts:
                    raw_utts[-1] = raw_utts[-1] + working[idx + 1]
                start = idx + 2
            else:
                start = idx + 1

    bounded_utts: list[str] = []
    for utt in raw_utts:
        bounded_utts.extend(
            _split_oversized_segment(utt, lang=lang, max_units=token_max_n, measure=_utt_len)
        )

    merged: list[str] = []
    current = ""
    for utt in bounded_utts:
        if current and _utt_len(current + utt) > token_max_n and _utt_len(current) > token_min_n:
            merged.append(current)
            current = ""
        current += utt
    if current:
        if (
            merged
            and _utt_len(current) < merge_len
            and _utt_len(merged[-1] + current) <= token_max_n
        ):
            merged[-1] += current
        else:
            merged.append(current)
    return merged


class CosyVoice3TextFrontend:
    """Text normalization and chunking frontend with optional WeText support."""

    def __init__(self, encode_fn: Callable[[str], list[int]]) -> None:
        self._encode = encode_fn
        self._inflect = inflect.engine()
        self._zh_normalizer: Any | None = None
        self._en_normalizer: Any | None = None
        try:
            from wetext import Normalizer

            self._zh_normalizer = Normalizer(lang="zh", remove_erhua=False)
            self._en_normalizer = Normalizer(lang="en")
            self.backend = "wetext"
            logger.info("Initialized WeText text normalization frontend.")
        except Exception as exc:
            self.backend = "basic"
            logger.warning("WeText unavailable (%s); falling back to basic normalization.", exc)

    def normalize(self, text: str, *, split: bool = True, enabled: bool = True) -> list[str]:
        """Normalize text and optionally split into bounded utterances.

        Passes through texts containing ``<|...|>`` markers unchanged so CosyVoice 3.0
        prompt markers and SSML controls are preserved verbatim.
        """
        if "<|" in text and "|>" in text:
            enabled = False
        if not enabled or not text:
            return [text] if text else []

        cleaned = text.strip()
        if not cleaned:
            return []

        if contains_chinese(cleaned):
            if self._zh_normalizer is not None:
                cleaned = str(self._zh_normalizer.normalize(cleaned))
            cleaned = cleaned.replace("\n", "")
            cleaned = replace_blank_between_cjk(cleaned)
            cleaned = replace_corner_mark(cleaned)
            cleaned = cleaned.replace(".", "。")
            cleaned = cleaned.replace(" - ", "，")
            cleaned = remove_brackets(cleaned)
            cleaned = _TRAILING_ZH_COMMA_RE.sub("。", cleaned)
            chunks = split_paragraph(cleaned, self._encode, lang="zh") if split else [cleaned]
        else:
            if self._en_normalizer is not None:
                cleaned = str(self._en_normalizer.normalize(cleaned))
            cleaned = spell_out_numbers(cleaned, self._inflect)
            chunks = split_paragraph(cleaned, self._encode, lang="en") if split else [cleaned]

        return [chunk for chunk in chunks if chunk and not is_only_punctuation(chunk)]
