"""Validated application settings."""

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, TypeAdapter

Provider = Literal["openai", "gemini", "openrouter"]
PROVIDER_API_KEY_ENV_VARS: dict[Provider, str] = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}
PROVIDER_MODEL_DEFAULTS: dict[Provider, tuple[str, str]] = {
    "openai": ("gpt-4o-mini", "gpt-4o-mini"),
    "gemini": ("gemini-3.8-flash", "gemini-3.8-flash"),
    "openrouter": ("openai/gpt-4o-mini", "openai/gpt-4o-mini"),
}

DEFAULT_IGNORED_PATTERNS = [
    ".git/",
    "venv/",
    ".venv/",
    "node_modules/",
    "__pycache__/",
    "dist/",
    "build/",
    "*.pyc",
    "*.pyo",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.webp",
    "*.ico",
    "*.pdf",
    "*.zip",
    "*.gz",
    "*.sqlite",
    "*.db",
]


class Settings(BaseModel):
    """Runtime configuration loaded from environment variables and `.env`."""

    model_config = ConfigDict(extra="forbid")

    provider: Provider = "openai"
    api_key: SecretStr | None = None
    file_analysis_model: str | None = Field(default=None, min_length=1)
    architectural_synthesis_model: str | None = Field(default=None, min_length=1)
    fallback_model: str | None = "gemini-3.5-flash-lite"
    max_file_size_bytes: int = Field(default=2_000_000, gt=0)
    chunk_size_chars: int = Field(default=12_000, gt=0)
    chunk_overlap_lines: int = Field(default=5, ge=0)
    ignored_patterns: list[str] = Field(default_factory=lambda: DEFAULT_IGNORED_PATTERNS.copy())

    @property
    def analysis_model(self) -> str:
        """Return the configured analysis model or the selected provider's default."""
        return self.file_analysis_model or PROVIDER_MODEL_DEFAULTS[self.provider][0]

    @property
    def synthesis_model(self) -> str:
        """Return the configured synthesis model or the selected provider's default."""
        return self.architectural_synthesis_model or PROVIDER_MODEL_DEFAULTS[self.provider][1]

    @classmethod
    def from_env(
        cls,
        env_file: Path | None = None,
        provider: Provider | None = None,
    ) -> "Settings":
        """Load settings from process environment and an optional dotenv file."""
        load_dotenv(dotenv_path=env_file or Path(".env"), override=False)
        selected_provider = provider or _environment_value("ARCHITECTOR_PROVIDER")
        if selected_provider is None:
            selected_provider = _detect_provider_from_api_key()
        selected_provider = TypeAdapter(Provider).validate_python(selected_provider)
        values: dict[str, object] = {"provider": selected_provider}
        api_key_env_var = PROVIDER_API_KEY_ENV_VARS[selected_provider]
        if api_key := _environment_value(api_key_env_var):
            values["api_key"] = api_key
        if model := _environment_value("ARCHITECTOR_FILE_ANALYSIS_MODEL"):
            values["file_analysis_model"] = model
        if model := _environment_value("ARCHITECTOR_SYNTHESIS_MODEL"):
            values["architectural_synthesis_model"] = model
        if model := _environment_value("ARCHITECTOR_FALLBACK_MODEL"):
            values["fallback_model"] = model
        return cls(**values)


def _environment_value(name: str) -> str | None:
    """Return a non-empty environment value without modifying it."""
    value = os.getenv(name)
    return value if value else None


def _detect_provider_from_api_key() -> Provider:
    """Choose a provider from configured keys, preferring OpenAI when several exist."""
    for provider in ("openai", "gemini", "openrouter"):
        if _environment_value(PROVIDER_API_KEY_ENV_VARS[provider]):
            return provider
    return "openai"
