"""CLI integration tests using a deterministic structured-output substitute."""

import subprocess
from pathlib import Path
from typing import TypeVar

import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

import architector.cli as cli
from architector.agents import FileAnalysisBatch
from architector.config import Settings

TModel = TypeVar("TModel", bound=BaseModel)


class FakeStructuredClient:
    """Provide structured responses without making network requests."""

    def __init__(
        self,
        expected_model: str = "gemini-3.8-flash",
        *,
        has_public_api: bool = False,
    ) -> None:
        self.expected_model = expected_model
        self.has_public_api = has_public_api

    def generate_structured(
        self,
        model: str,
        prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        assert model == self.expected_model
        assert prompt
        if response_model is FileAnalysisBatch:
            return response_model.model_validate(
                {
                    "analyses": [
                        {
                            "file_path": ".gitignore",
                            "role_summary": "Repository ignore configuration.",
                        },
                        {
                            "file_path": "main.py",
                            "role_summary": "Application entry point.",
                        },
                    ]
                }
            )
        return response_model.model_validate(
            {
                "system_overview": "A small application.",
                "data_flow_description": "The entry point starts the application.",
                "mermaid_architecture_diagram": 'flowchart TD\nA["Application"]',
                "mermaid_sequence_diagram": "sequenceDiagram\nparticipant A as Application",
                "has_public_api": self.has_public_api,
            }
        )


def test_analyze_writes_only_architecture_and_removes_old_api_spec(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / ".gitignore").write_text("generated/\n", encoding="utf-8")
    (tmp_path / "main.py").write_text("def main():\n    return None\n", encoding="utf-8")
    output_dir = tmp_path / "generated"
    output_dir.mkdir()
    (output_dir / "API_SPEC.md").write_text("stale output\n", encoding="utf-8")
    monkeypatch.setattr(
        Settings,
        "from_env",
        classmethod(lambda cls: Settings(api_key="test-key", provider="gemini")),
    )

    def create_fake_client(
        settings: Settings,
        *,
        on_model_fallback: object,
    ) -> FakeStructuredClient:
        assert settings.provider == "gemini"
        assert settings.fallback_model == "gemini-3.5-flash-lite"
        assert callable(on_model_fallback)
        return FakeStructuredClient(has_public_api=True)

    monkeypatch.setattr(cli, "create_llm_client", create_fake_client)

    result = CliRunner().invoke(
        cli.app,
        ["analyze", str(tmp_path), "--output-dir", str(output_dir)],
    )

    assert result.exit_code == 0, result.output
    architecture = output_dir / "ARCHITECTURE.md"
    assert architecture.is_file()
    assert "## Executive summary" in architecture.read_text(encoding="utf-8")
    assert not (output_dir / "API_SPEC.md").exists()
    assert "API_SPEC.md" not in result.output
    assert "Analysis complete" in result.output


def test_analyze_selects_openai_and_accepts_api_key_option(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / ".gitignore").write_text("docs/\n", encoding="utf-8")
    (tmp_path / "main.py").write_text("def main():\n    return None\n", encoding="utf-8")
    monkeypatch.setattr(
        Settings,
        "from_env",
        classmethod(lambda cls, provider=None: Settings(provider=provider or "openai")),
    )

    def create_fake_client(
        settings: Settings,
        *,
        on_model_fallback: object,
    ) -> FakeStructuredClient:
        assert settings.provider == "openai"
        assert settings.api_key is not None
        assert settings.api_key.get_secret_value() == "test-key"
        assert callable(on_model_fallback)
        return FakeStructuredClient(expected_model="gpt-4o-mini")

    monkeypatch.setattr(cli, "create_llm_client", create_fake_client)

    result = CliRunner().invoke(
        cli.app,
        [
            "analyze",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "docs"),
            "--provider",
            "openai",
            "--api-key",
            "test-key",
        ],
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "docs" / "ARCHITECTURE.md").is_file()


def test_analyze_clones_github_url_until_documentation_is_written(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clone_paths: list[Path] = []

    def fake_git_clone(
        command: list[str],
        *,
        check: bool,
        capture_output: bool,
        text: bool,
        timeout: int,
    ) -> subprocess.CompletedProcess[str]:
        clone_path = Path(command[-1])
        clone_paths.append(clone_path)
        clone_path.mkdir()
        (clone_path / ".gitignore").write_text("", encoding="utf-8")
        (clone_path / "main.py").write_text("app = True\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr("architector.repository.subprocess.run", fake_git_clone)
    monkeypatch.setattr(
        Settings,
        "from_env",
        classmethod(lambda cls, provider=None: Settings(api_key="test-key", provider="gemini")),
    )

    class CloneCheckingClient(FakeStructuredClient):
        def generate_structured(
            self,
            model: str,
            prompt: str,
            response_model: type[TModel],
        ) -> TModel:
            assert clone_paths[0].is_dir()
            return super().generate_structured(model, prompt, response_model)

    def create_client(
        settings: Settings,
        *,
        on_model_fallback: object,
    ) -> CloneCheckingClient:
        assert settings.provider == "gemini"
        assert callable(on_model_fallback)
        return CloneCheckingClient()

    monkeypatch.setattr(cli, "create_llm_client", create_client)
    output_dir = tmp_path / "docs"

    result = CliRunner().invoke(
        cli.app,
        [
            "analyze",
            "https://github.com/example/project",
            "--output-dir",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Analysis complete" in result.output
    assert (output_dir / "ARCHITECTURE.md").is_file()
    assert len(clone_paths) == 1
    assert not clone_paths[0].exists()
