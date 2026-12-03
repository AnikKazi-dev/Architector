"""Provider clients for structured-output requests."""

import copy
import time
from collections.abc import Callable
from typing import Protocol, TypeVar

from google import genai
from google.genai import types
from google.genai.errors import APIError as GeminiAPIError
from openai import APIConnectionError, OpenAI
from openai import APIError as OpenAIAPIError
from pydantic import BaseModel, SecretStr

from architector.config import Settings

TModel = TypeVar("TModel", bound=BaseModel)
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
ModelFallbackCallback = Callable[[str, str], None]
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class StructuredOutputClient(Protocol):
    """Interface shared by all providers used in the LangGraph workflow."""

    def generate_structured(
        self,
        model: str,
        prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        """Return a response validated against a Pydantic model."""


class GeminiFallbackError(ValueError):
    """Raised when both the selected Gemini model and its fallback fail."""


class GeminiClient:
    """Request Pydantic-validated JSON from Gemini with transient-error retries."""

    def __init__(
        self,
        api_key: SecretStr | str,
        *,
        max_retries: int = 3,
        base_delay_seconds: float = 1.0,
        fallback_model: str | None = None,
        on_model_fallback: ModelFallbackCallback | None = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if base_delay_seconds < 0:
            raise ValueError("base_delay_seconds cannot be negative")
        if fallback_model is not None and not fallback_model.strip():
            raise ValueError("fallback_model cannot be empty")
        key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        self._client = genai.Client(api_key=key)
        self._max_retries = max_retries
        self._base_delay_seconds = base_delay_seconds
        self._fallback_model = fallback_model
        self._on_model_fallback = on_model_fallback

    def generate_structured(
        self,
        model: str,
        prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        """Generate structured JSON and validate it against the supplied model."""
        try:
            return self._generate_with_retries(model, prompt, response_model)
        except GeminiAPIError as primary_error:
            fallback_model = self._fallback_model
            if primary_error.code != 503 or fallback_model is None or fallback_model == model:
                raise
            if self._on_model_fallback is not None:
                self._on_model_fallback(model, fallback_model)
            try:
                return self._generate_with_retries(fallback_model, prompt, response_model)
            except GeminiAPIError as fallback_error:
                raise GeminiFallbackError(
                    f"Gemini model {model!r} remained unavailable after retries, and "
                    f"fallback model {fallback_model!r} also failed: {fallback_error}"
                ) from fallback_error

    def _generate_with_retries(
        self,
        model: str,
        prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        """Retry one model on rate limits and transient service errors."""
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=response_model,
                    ),
                )
                return _parse_gemini_response(response, response_model)
            except GeminiAPIError as error:
                if error.code not in RETRYABLE_STATUS_CODES or attempt == self._max_retries:
                    raise
                time.sleep(self._base_delay_seconds * (2**attempt))
        raise RuntimeError("Gemini request retry loop terminated unexpectedly")


class OpenAICompatibleClient:
    """Use OpenAI's JSON-schema chat API, including OpenRouter's compatible endpoint."""

    def __init__(
        self,
        api_key: SecretStr | str,
        *,
        base_url: str | None = None,
        max_retries: int = 3,
        base_delay_seconds: float = 1.0,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if base_delay_seconds < 0:
            raise ValueError("base_delay_seconds cannot be negative")
        key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        if base_url is None:
            self._client = OpenAI(api_key=key, max_retries=0)
        else:
            self._client = OpenAI(api_key=key, base_url=base_url, max_retries=0)
        self._max_retries = max_retries
        self._base_delay_seconds = base_delay_seconds

    def generate_structured(
        self,
        model: str,
        prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        """Generate strict JSON-schema output and validate the returned JSON."""
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": _schema_name(response_model),
                            "strict": True,
                            "schema": _openai_json_schema(response_model),
                        },
                    },
                )
                if not response.choices:
                    raise ValueError(
                        f"OpenAI-compatible provider returned no choices for "
                        f"{response_model.__name__}"
                    )
                content = response.choices[0].message.content
                if not content:
                    raise ValueError(
                        f"OpenAI-compatible provider returned no structured content for "
                        f"{response_model.__name__}"
                    )
                try:
                    return response_model.model_validate_json(content)
                except ValueError as error:
                    raise ValueError(
                        f"OpenAI-compatible provider returned invalid "
                        f"{response_model.__name__} JSON"
                    ) from error
            except OpenAIAPIError as error:
                status_code = getattr(error, "status_code", None)
                retryable = status_code in RETRYABLE_STATUS_CODES or isinstance(
                    error, APIConnectionError
                )
                if not retryable or attempt == self._max_retries:
                    raise
                time.sleep(self._base_delay_seconds * (2**attempt))
        raise RuntimeError("OpenAI-compatible request retry loop terminated unexpectedly")


def create_llm_client(
    settings: Settings,
    *,
    on_model_fallback: ModelFallbackCallback | None = None,
) -> StructuredOutputClient:
    """Create the configured provider client, preserving Gemini's model fallback."""
    if settings.api_key is None:
        raise ValueError(f"No API key configured for provider {settings.provider!r}")
    if settings.provider == "gemini":
        return GeminiClient(
            settings.api_key,
            fallback_model=settings.fallback_model,
            on_model_fallback=on_model_fallback,
        )
    if settings.provider == "openrouter":
        return OpenAICompatibleClient(settings.api_key, base_url=OPENROUTER_BASE_URL)
    return OpenAICompatibleClient(settings.api_key)


def _parse_gemini_response(
    response: types.GenerateContentResponse,
    response_model: type[TModel],
) -> TModel:
    """Parse and validate the SDK's parsed response or its JSON text."""
    if response.parsed is not None:
        return response_model.model_validate(response.parsed)
    if response.text:
        try:
            return response_model.model_validate_json(response.text)
        except ValueError as error:
            raise ValueError(
                f"Gemini returned invalid {response_model.__name__} JSON"
            ) from error
    raise ValueError(f"Gemini returned no structured content for {response_model.__name__}")


def _openai_json_schema(response_model: type[BaseModel]) -> dict[str, object]:
    """Prepare a Pydantic schema for strict OpenAI-compatible structured output."""
    schema = copy.deepcopy(response_model.model_json_schema())

    def normalize(value: object) -> None:
        if isinstance(value, dict):
            properties = value.get("properties")
            if isinstance(properties, dict):
                value["additionalProperties"] = False
                value["required"] = list(properties)
            value.pop("default", None)
            for nested in value.values():
                normalize(nested)
        elif isinstance(value, list):
            for nested in value:
                normalize(nested)

    normalize(schema)
    return schema


def _schema_name(response_model: type[BaseModel]) -> str:
    """Convert a model class name to the identifier accepted by JSON Schema APIs."""
    name = "".join(
        character.lower() if character.isalnum() else "_"
        for character in response_model.__name__
    )
    return name.strip("_") or "structured_response"
