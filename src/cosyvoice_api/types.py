"""Zero-dependency shared type aliases used across config, engine, API, and model layers."""

from __future__ import annotations

from typing import Literal

LLMVariant = Literal["rl", "base"]
PrecisionMode = Literal["auto", "bf16", "fp16", "fp32"]
CompileMode = Literal["none", "default", "reduce-overhead"]
ModelSource = Literal["auto", "huggingface", "modelscope"]
LogFormat = Literal["console", "json"]
