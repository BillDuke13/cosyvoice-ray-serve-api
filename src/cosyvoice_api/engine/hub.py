"""Dual-hub FileLock-guarded downloader (HuggingFace Hub + ModelScope) for CosyVoice 3.0."""

from __future__ import annotations

import logging
from pathlib import Path

from filelock import FileLock

from cosyvoice_api.config import ModelSettings

logger = logging.getLogger(__name__)

BASE_REQUIRED_FILES: tuple[str, ...] = (
    "cosyvoice3.yaml",
    "flow.pt",
    "hift.pt",
    "campplus.onnx",
    "speech_tokenizer_v3.onnx",
    "CosyVoice-BlankEN/config.json",
    "CosyVoice-BlankEN/vocab.json",
    "CosyVoice-BlankEN/merges.txt",
    "CosyVoice-BlankEN/tokenizer_config.json",
)


def required_model_files(llm_variant: str = "rl") -> tuple[str, ...]:
    """Return all required local files for the selected CosyVoice 3.0 LLM variant."""
    llm_file = "llm.rl.pt" if llm_variant == "rl" else "llm.pt"
    return (llm_file, *BASE_REQUIRED_FILES)


def model_files_present(model_dir: Path, *, llm_variant: str = "rl") -> bool:
    """Verify every required model artifact exists under ``model_dir``."""
    return all((model_dir / rel).exists() for rel in required_model_files(llm_variant))


def _download_from_huggingface(
    model_id: str,
    local_dir: Path,
    revision: str,
    *,
    allow_patterns: list[str] | None = None,
) -> None:
    from huggingface_hub import snapshot_download

    logger.info(
        "Downloading %s (revision=%s) from HuggingFace Hub into %s.",
        model_id,
        revision,
        local_dir,
    )
    snapshot_download(
        repo_id=model_id,
        local_dir=str(local_dir),
        revision=revision,
        allow_patterns=allow_patterns,
    )


def _download_from_modelscope(
    model_id: str,
    local_dir: Path,
    revision: str,
    *,
    allow_patterns: list[str] | None = None,
) -> None:
    from modelscope import snapshot_download

    logger.info(
        "Downloading %s (revision=%s) from ModelScope into %s.",
        model_id,
        revision,
        local_dir,
    )
    snapshot_download(
        model_id,
        local_dir=str(local_dir),
        revision=revision,
        allow_patterns=allow_patterns,
    )


def ensure_model_downloaded(model_dir: Path, model_settings: ModelSettings) -> Path:
    """Download CosyVoice 3.0 weights if absent using an inter-process FileLock.

    Supports ``huggingface``, ``modelscope``, or ``auto`` (HuggingFace first, then ModelScope).
    """
    variant = model_settings.llm_variant
    if model_files_present(model_dir, llm_variant=variant):
        logger.info("Using local CosyVoice 3.0 weights at %s (variant=%s).", model_dir, variant)
        return model_dir

    model_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = model_dir.parent / f".{model_dir.name}.download.lock"
    patterns = list(required_model_files(variant))
    # Fetch optional tokenizer metadata while skipping unused 1 GB BlankEN safetensors.
    patterns.extend(
        ["CosyVoice-BlankEN/tokenizer.json", "CosyVoice-BlankEN/special_tokens_map.json"]
    )

    with FileLock(str(lock_path)):
        if model_files_present(model_dir, llm_variant=variant):
            logger.info("Using local CosyVoice 3.0 weights at %s (variant=%s).", model_dir, variant)
            return model_dir

        source = model_settings.model_source
        errors: list[tuple[str, Exception]] = []

        if source in {"auto", "huggingface"}:
            try:
                _download_from_huggingface(
                    model_settings.model_id,
                    model_dir,
                    model_settings.hf_revision,
                    allow_patterns=patterns,
                )
            except Exception as exc:
                errors.append(("huggingface", exc))
                if source == "huggingface":
                    raise RuntimeError(
                        f"Failed to download {model_settings.model_id} from HuggingFace Hub: {exc}"
                    ) from exc
                logger.warning(
                    "HuggingFace Hub download failed (%s); falling back to ModelScope.", exc
                )

        if not model_files_present(model_dir, llm_variant=variant) and source in {
            "auto",
            "modelscope",
        }:
            try:
                _download_from_modelscope(
                    model_settings.model_id,
                    model_dir,
                    model_settings.modelscope_revision,
                    allow_patterns=patterns,
                )
            except Exception as exc:
                errors.append(("modelscope", exc))
                raise RuntimeError(
                    f"Failed to download {model_settings.model_id} from ModelScope: {exc}"
                ) from exc

        if not model_files_present(model_dir, llm_variant=variant):
            missing = [
                rel for rel in required_model_files(variant) if not (model_dir / rel).exists()
            ]
            raise FileNotFoundError(
                f"Downloaded model directory {model_dir} is missing required files: {missing} "
                f"(errors={errors!r})."
            )

    return model_dir
