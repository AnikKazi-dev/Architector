"""Tests for structured provider output and transient API retries."""

from collections.abc import Callable
from types import SimpleNamespace

import httpx
import pytest
from google.genai import types
from google.genai.errors import APIError
from openai import APIStatusError
from pydantic import BaseModel

from architector.agents import FileAnalysisBatch
from architector.config import Settings
from architector.llm import (
    OPENROUTER_BASE_URL,
    GeminiClient,
    OpenAICompatibleClient,
    create_llm_client,
)
from architector.state import ArchitectureBlueprint


class ExampleOutput(BaseModel):
    """Minimal response model for client tests."""

    answer: str


class FakeModels:
    """Return queued outputs or raise queued exceptions from Gemini requests."""

    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = outcomes
        self.calls = 0
        self.requested_models: list[object] = []
        self.last_model: object | None = None
        self.last_config: object | None = None

    def generate_content(self, **kwargs: object) -> object:
        self.last_model = kwargs["model"]
        self.requested_models.append(kwargs["model"])
        self.last_config = kwargs["config"]
        outcome = self.outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeCompletions:
    """Capture OpenAI-compatible requests and return queued responses."""

    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = outcomes
        self.calls = 0
        self.last_request: dict[str, object] | None = None

    def create(self, **kwargs: object) -> object:
        self.last_request = kwargs
        outcome = self.outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _client(
    outcomes: list[object],
    monkeypatch: pytest.MonkeyPatch,
    *,
    fallback_model: str | None = None,
    on_model_fallback: Callable[[str, str], None] | None = None,
) -> GeminiClient:
    client = GeminiClient(
        "test-key",
        max_retries=3,
        base_delay_seconds=0.25,
        fallback_model=fallback_model,
        on_model_fallback=on_model_fallback,
    )
    client._client = SimpleNamespace(models=FakeModels(outcomes))

    def no_wait(seconds: float) -> None:
        assert seconds >= 0

    monkeypatch.setattr("architector.llm.time.sleep", no_wait)
    return client


def test_retries_rate_limits_and_service_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = FakeModels(
        [
            APIError(429, {"error": "rate limited"}),
            APIError(503, {"error": "unavailable"}),
            SimpleNamespace(parsed=ExampleOutput(answer="ready"), text=None),
        ]
    )
    client = _client([], monkeypatch)
    client._client = SimpleNamespace(models=models)
    delays: list[float] = []
    monkeypatch.setattr("architector.llm.time.sleep", delays.append)

    result = client.generate_structured("gemini-fast", "prompt", ExampleOutput)

    assert result.answer == "ready"
    assert models.calls == 3
    assert delays == [0.25, 0.5]
    assert models.last_model == "gemini-fast"
    assert models.last_config.response_mime_type == "application/json"
    assert models.last_config.response_schema is ExampleOutput


def test_does_not_retry_non_transient_api_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    models = FakeModels([APIError(400, {"error": "bad request"})])
    client = _client([], monkeypatch)
    client._client = SimpleNamespace(models=models)

    with pytest.raises(APIError):
        client.generate_structured("gemini-fast", "prompt", ExampleOutput)

    assert models.calls == 1


def test_stops_after_three_transient_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    models = FakeModels([APIError(503, {"error": "unavailable"}) for _ in range(4)])
    client = _client([], monkeypatch)
    client._client = SimpleNamespace(models=models)
    delays: list[float] = []
    monkeypatch.setattr("architector.llm.time.sleep", delays.append)

    with pytest.raises(APIError):
        client.generate_structured("gemini-fast", "prompt", ExampleOutput)

    assert models.calls == 4
    assert delays == [0.25, 0.5, 1.0]


def test_falls_back_to_configured_model_after_503_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = FakeModels(
        [
            APIError(503, {"error": "overloaded"}),
            APIError(503, {"error": "overloaded"}),
            APIError(503, {"error": "overloaded"}),
            APIError(503, {"error": "overloaded"}),
            SimpleNamespace(parsed=ExampleOutput(answer="fallback worked"), text=None),
        ]
    )
    fallbacks: list[tuple[str, str]] = []
    client = _client(
        [],
        monkeypatch,
        fallback_model="gemini-3.5-flash-lite",
        on_model_fallback=lambda primary, fallback: fallbacks.append((primary, fallback)),
    )
    client._client = SimpleNamespace(models=models)

    result = client.generate_structured("gemini-3.8-flash", "prompt", ExampleOutput)

    assert result.answer == "fallback worked"
    assert models.requested_models == ["gemini-3.8-flash"] * 4 + ["gemini-3.5-flash-lite"]
    assert fallbacks == [("gemini-3.8-flash", "gemini-3.5-flash-lite")]


def test_does_not_fallback_on_bad_request(monkeypatch: pytest.MonkeyPatch) -> None:
    models = FakeModels([APIError(400, {"error": "bad request"})])
    client = _client(
        [],
        monkeypatch,
        fallback_model="gemini-3.5-flash-lite",
    )
    client._client = SimpleNamespace(models=models)

    with pytest.raises(APIError):
        client.generate_structured("gemini-3.8-flash", "prompt", ExampleOutput)

    assert models.requested_models == ["gemini-3.8-flash"]


def test_rejects_empty_or_invalid_structured_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client([SimpleNamespace(parsed=None, text="not json")], monkeypatch)

    with pytest.raises(ValueError, match="invalid ExampleOutput JSON"):
        client.generate_structured("gemini-fast", "prompt", ExampleOutput)


@pytest.mark.parametrize("response_model", [FileAnalysisBatch, ArchitectureBlueprint])
def test_gemini_schema_omits_unsupported_additional_properties(
    response_model: type[BaseModel],
) -> None:
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=response_model,
    )
    assert config.response_schema is response_model
    schema = response_model.model_json_schema()

    def contains_additional_properties(value: object) -> bool:
        if isinstance(value, dict):
            return "additionalProperties" in value or any(
                contains_additional_properties(nested) for nested in value.values()
            )
        if isinstance(value, list):
            return any(contains_additional_properties(nested) for nested in value)
        return False

    assert not contains_additional_properties(schema)


def test_openai_compatible_client_sends_strict_schema_and_parses_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion = FakeCompletions(
        [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=(
                                '{"analyses":[{"file_path":"main.py",'
                                '"role_summary":"Entry point","key_components":[],'
                                '"dependencies_and_imports":[],"exposed_interfaces":[]}]}'
                            )
                        )
                    )
                ]
            )
        ]
    )
    fake_openai_client = SimpleNamespace(
        chat=SimpleNamespace(completions=completion),
    )
    constructor_args: dict[str, object] = {}

    def fake_openai(**kwargs: object) -> object:
        constructor_args.update(kwargs)
        return fake_openai_client

    monkeypatch.setattr("architector.llm.OpenAI", fake_openai)
    client = OpenAICompatibleClient("test-key", base_url="https://router.example/v1")

    result = client.generate_structured(
        "openai/example-model",
        "Analyze this file.",
        FileAnalysisBatch,
    )

    assert result.analyses[0].file_path == "main.py"
    assert constructor_args == {
        "api_key": "test-key",
        "base_url": "https://router.example/v1",
        "max_retries": 0,
    }
    assert completion.last_request is not None
    response_format = completion.last_request["response_format"]
    assert isinstance(response_format, dict)
    assert response_format["type"] == "json_schema"
    schema_info = response_format["json_schema"]
    assert isinstance(schema_info, dict)
    assert schema_info["strict"] is True
    schema = schema_info["schema"]
    assert isinstance(schema, dict)

    def assert_strict_objects(value: object) -> None:
        if isinstance(value, dict):
            properties = value.get("properties")
            if isinstance(properties, dict):
                assert value["additionalProperties"] is False
                assert value["required"] == list(properties)
            for nested in value.values():
                assert_strict_objects(nested)
        elif isinstance(value, list):
            for nested in value:
                assert_strict_objects(nested)

    assert_strict_objects(schema)


def test_openai_compatible_client_retries_rate_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rate_limit = APIStatusError(
        "rate limited",
        response=httpx.Response(
            429,
            request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        ),
        body={"error": "rate limited"},
    )
    completion = FakeCompletions(
        [
            rate_limit,
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer":"ok"}'))]
            ),
        ]
    )
    monkeypatch.setattr(
        "architector.llm.OpenAI",
        lambda **_kwargs: SimpleNamespace(chat=SimpleNamespace(completions=completion)),
    )
    delays: list[float] = []
    monkeypatch.setattr("architector.llm.time.sleep", delays.append)
    client = OpenAICompatibleClient("test-key", max_retries=1, base_delay_seconds=0.25)

    result = client.generate_structured("gpt-4o-mini", "prompt", ExampleOutput)

    assert result.answer == "ok"
    assert completion.calls == 2
    assert delays == [0.25]


def test_factory_uses_openrouter_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructor_args: dict[str, object] = {}

    def fake_openai(**kwargs: object) -> object:
        constructor_args.update(kwargs)
        return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions([])))

    monkeypatch.setattr("architector.llm.OpenAI", fake_openai)

    client = create_llm_client(Settings(provider="openrouter", api_key="test-key"))

    assert isinstance(client, OpenAICompatibleClient)
    assert constructor_args == {
        "api_key": "test-key",
        "base_url": OPENROUTER_BASE_URL,
        "max_retries": 0,
    }
