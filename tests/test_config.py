"""Tests for pydantic-settings configuration and validation bounds."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from cosyvoice_api.config import IngressSettings, ModelSettings, Settings, WorkerSettings


def test_default_model_settings_prefer_rl_checkpoint() -> None:
    model = ModelSettings()
    assert model.model_id == "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
    assert model.llm_variant == "rl"
    assert model.checkpoint_filename == "llm.rl.pt"
    assert model.model_source == "auto"

    base_model = ModelSettings(llm_variant="base")
    assert base_model.checkpoint_filename == "llm.pt"


def test_worker_settings_scale_to_zero_autoscaling_config() -> None:
    worker = WorkerSettings(
        min_replicas=0,
        max_replicas=4,
        downscale_to_zero_delay_s=600.0,
    )
    auto = worker.to_autoscaling_config()
    assert auto["min_replicas"] == 0
    assert auto["initial_replicas"] == 0
    assert auto["max_replicas"] == 4
    assert auto["downscale_to_zero_delay_s"] == 600.0

    # Raising min_replicas without setting initial_replicas must default initial_replicas to min
    scaled_up = WorkerSettings(min_replicas=2, max_replicas=4)
    assert scaled_up.to_autoscaling_config()["initial_replicas"] == 2


def test_worker_and_ingress_bounds_reject_invalid_replica_ranges() -> None:
    with pytest.raises(ValidationError):
        WorkerSettings(min_replicas=3, max_replicas=2)

    with pytest.raises(ValidationError):
        WorkerSettings(min_replicas=2, initial_replicas=1, max_replicas=4)

    with pytest.raises(ValidationError):
        IngressSettings(min_replicas=5, max_replicas=2)

    with pytest.raises(ValidationError):
        IngressSettings(min_replicas=2, initial_replicas=1, max_replicas=4)


def test_settings_env_parsing_populate_by_name_and_empty_cors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COSYVOICE_ROOT_DIR", str(tmp_path))
    monkeypatch.setenv("SERVE_PORT", "9123")
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "https://a.example, https://b.example")
    monkeypatch.setenv("COSYVOICE_API_KEYS", "key-1, key-2 ")
    monkeypatch.setenv("LOG_LEVEL", "debug")

    settings = Settings()
    settings.ensure_runtime_dirs()

    assert settings.serve_port == 9123
    assert settings.cors_origins_list == ["https://a.example", "https://b.example"]
    assert settings.api_keys_set == frozenset({"key-1", "key-2"})
    assert settings.log_level == "DEBUG"
    assert settings.pretrained_models_dir.exists()
    assert settings.custom_voices_dir.exists()

    # populate_by_name=True allows field-name kwargs without silently dropping api_keys
    direct = Settings(api_keys="direct-secret", cors_allow_origins="", root_dir=tmp_path)
    assert direct.api_keys_set == frozenset({"direct-secret"})
    # Explicitly empty CORS_ALLOW_ORIGINS disables CORS instead of reverting to "*"
    assert direct.cors_origins_list == []
