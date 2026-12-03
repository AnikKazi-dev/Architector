"""Tests for provider selection, credentials, and default models."""

from pathlib import Path

import pytest

from architector.config import Provider, Settings


@pytest.mark.parametrize(
    ("provider", "key_name", "expected_model"),
    [
        ("openai", "OPENAI_API_KEY", "gpt-4o-mini"),
        ("gemini", "GEMINI_API_KEY", "gemini-3.8-flash"),
        ("openrouter", "OPENROUTER_API_KEY", "openai/gpt-4o-mini"),
    ],
)
def test_from_env_loads_selected_provider_key_and_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: Provider,
    key_name: str,
    expected_model: str,
) -> None:
    for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(key_name, "test-secret")

    settings = Settings.from_env(tmp_path / "missing.env", provider=provider)

    assert settings.provider == provider
    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "test-secret"
    assert settings.analysis_model == expected_model
    assert settings.synthesis_model == expected_model


def test_provider_is_detected_from_available_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "ARCHITECTOR_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")

    settings = Settings.from_env(tmp_path / "missing.env")

    assert settings.provider == "gemini"
    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "gemini-secret"


def test_openai_key_takes_precedence_when_multiple_keys_exist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-secret")
    monkeypatch.delenv("ARCHITECTOR_PROVIDER", raising=False)

    settings = Settings.from_env(tmp_path / "missing.env")

    assert settings.provider == "openai"
    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "openai-secret"


def test_explicit_provider_overrides_key_detection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")

    settings = Settings.from_env(tmp_path / "missing.env", provider="gemini")

    assert settings.provider == "gemini"
    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "gemini-secret"


def test_rejects_unknown_provider_from_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARCHITECTOR_PROVIDER", "unknown")

    with pytest.raises(ValueError):
        Settings.from_env(tmp_path / "missing.env")
