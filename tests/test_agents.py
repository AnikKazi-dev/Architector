"""Tests for agent batching, diagram validation, and graph synthesis."""

from typing import TypeVar

from pydantic import BaseModel

from architector.agents import (
    FileAnalysisBatch,
    code_analyst_node,
    system_architect_node,
    technical_writer_node,
)
from architector.config import Settings
from architector.graph import build_graph, initial_state
from architector.mermaid import validate_blueprint_diagrams
from architector.scanner import FileChunk, ScanResult
from architector.state import ArchitectorState, ArchitectureBlueprint, FileAnalysis

TModel = TypeVar("TModel", bound=BaseModel)


class FakeGeminiClient:
    """Return deterministic structured values for a complete graph run."""

    def __init__(self) -> None:
        self.models: list[str] = []
        self.prompts: list[str] = []

    def generate_structured(self, model: str, prompt: str, response_model: type[TModel]) -> TModel:
        self.models.append(model)
        self.prompts.append(prompt)
        if response_model is FileAnalysisBatch:
            return response_model.model_validate(
                {
                    "analyses": [
                        {
                            "file_path": "src/main.py",
                            "role_summary": "Provides the CLI entry point.",
                            "key_components": ["analyze command"],
                            "exposed_interfaces": ["CLI command: architector analyze <repo_path>"],
                        }
                    ]
                }
            )
        return response_model.model_validate(
            {
                "system_overview": "A small CLI application.",
                "tech_stack": ["Python"],
                "core_modules": ["src/main.py: CLI application entry point"],
                "data_flow_description": "The CLI parses arguments and dispatches analysis.",
                "mermaid_architecture_diagram": (
                    "```mermaid\ngraph TD\nA[CLI] --> B[Analyzer]\n```"
                ),
                "mermaid_sequence_diagram": (
                    '```mermaid\nsequence diagram\nparticipant A as "CLI"\n'
                    'participant B as "Analyzer"\nA->>B: Analyze repository\n```'
                ),
                "has_public_api": False,
            }
        )


def _scan_result() -> ScanResult:
    return ScanResult(
        repository_path=".",
        directory_tree=".\n`-- src\n    `-- main.py",
        included_files=["src/main.py", "pyproject.toml"],
        priority_files=["pyproject.toml"],
        manifest_contents={"pyproject.toml": "[project]\nname = 'demo'\n"},
        file_chunks=[
            FileChunk(
                relative_path="src/main.py",
                start_line=1,
                end_line=3,
                content="def app():\n    pass\n",
            )
        ],
        file_character_counts={"src/main.py": 21, "pyproject.toml": 22},
        total_characters=43,
    )


def test_analyst_batches_small_files_with_explicit_boundaries() -> None:
    class Client:
        prompts: list[str]

        def __init__(self) -> None:
            self.prompts = []

        def generate_structured(
            self, model: str, prompt: str, response_model: type[TModel]
        ) -> TModel:
            assert model == "gemini-3.8-flash"
            assert response_model is FileAnalysisBatch
            self.prompts.append(prompt)
            return response_model.model_validate(
                {
                    "analyses": [
                        {"file_path": path, "role_summary": "A source file."}
                        for path in ("a.py", "b.py")
                    ]
                }
            )

    client = Client()
    state: ArchitectorState = {
        **initial_state(_scan_result()),
        "file_chunks": [
            FileChunk(relative_path="a.py", start_line=1, end_line=1, content="a = 1"),
            FileChunk(relative_path="b.py", start_line=1, end_line=1, content="b = 2"),
        ],
    }

    result = code_analyst_node(state, client, Settings(provider="gemini"))

    assert len(client.prompts) == 1
    assert '<repository_file path="a.py"' in client.prompts[0]
    assert '<repository_file path="b.py"' in client.prompts[0]
    assert len(result["file_analyses"]) == 2


def test_analyst_ignores_out_of_batch_paths_and_reports_warning() -> None:
    class Client:
        def generate_structured(
            self,
            model: str,
            prompt: str,
            response_model: type[TModel],
        ) -> TModel:
            assert response_model is FileAnalysisBatch
            return response_model.model_validate(
                {
                    "analyses": [
                        {"file_path": "src/main.py", "role_summary": "Application entry point."},
                        {
                            "file_path": "Data/metadata_summer_data.csv",
                            "role_summary": "Unexpected file.",
                        },
                    ]
                }
            )

    result = code_analyst_node(
        initial_state(_scan_result()),
        Client(),
        Settings(provider="openai"),
    )

    assert result["errors"] == []
    assert [analysis.file_path for analysis in result["file_analyses"]] == ["src/main.py"]
    assert len(result["warnings"]) == 1
    assert "Data/metadata_summer_data.csv" in result["warnings"][0]


def test_mermaid_validator_rejects_unquoted_labels_and_fences() -> None:
    architecture = "flowchart TD\nA[Unquoted Label]"
    sequence = "sequenceDiagram\nparticipant A as CLI"

    try:
        validate_blueprint_diagrams(architecture, sequence)
    except ValueError as error:
        assert "Invalid architecture diagram" in str(error)
    else:
        raise AssertionError("unquoted Mermaid node labels must be rejected")

    try:
        validate_blueprint_diagrams(
            '```mermaid\nflowchart TD\nA["CLI"]\n```',
            sequence,
        )
    except ValueError as error:
        assert "code fences" in str(error)
    else:
        raise AssertionError("Mermaid fields containing Markdown fences must be rejected")

    try:
        validate_blueprint_diagrams(
            'flowchart TD\nA(bad)["Quoted label"]',
            sequence,
        )
    except ValueError as error:
        assert "Invalid architecture diagram" in str(error)
    else:
        raise AssertionError("node IDs with parentheses must be rejected")


def test_graph_generates_markdown_and_detects_cli_interface() -> None:
    client = FakeGeminiClient()
    settings = Settings(provider="gemini")
    graph = build_graph(client, settings)

    result = graph.invoke(initial_state(_scan_result()))

    assert client.models == ["gemini-3.8-flash", "gemini-3.8-flash"]
    assert result["errors"] == []
    assert "## Executive summary" in result["generated_markdown"]
    assert "```mermaid" in result["generated_markdown"]
    assert 'A["CLI"]' in result["generated_markdown"]
    assert "graph TD" not in result["generated_markdown"]
    assert "participant A as CLI" in result["generated_markdown"]

def test_writer_includes_interfaces_in_architecture_document_only() -> None:
    state = initial_state(_scan_result())
    state["file_analyses"] = [
        FileAnalysis(
            file_path="src/main.py",
            role_summary="HTTP route definitions.",
            exposed_interfaces=["GET /users: Lists users"],
        )
    ]
    state["blueprint"] = ArchitectureBlueprint(
        system_overview="A web service.",
        data_flow_description="Requests are served by the application.",
        mermaid_architecture_diagram='flowchart TD\nA["Client"]',
        mermaid_sequence_diagram="sequenceDiagram\nparticipant A as Client",
        has_public_api=False,
    )

    result = technical_writer_node(state)

    assert set(result) == {"generated_markdown"}
    assert "GET /users: Lists users" in result["generated_markdown"]


def test_architect_retries_invalid_diagrams_with_repair_prompt() -> None:
    class RepairClient:
        prompts: list[str]

        def __init__(self) -> None:
            self.prompts = []

        def generate_structured(
            self, model: str, prompt: str, response_model: type[TModel]
        ) -> TModel:
            assert model == "gemini-3.8-flash"
            self.prompts.append(prompt)
            diagram = (
                "flowchart TD\nnot a Mermaid statement"
                if len(self.prompts) == 1
                else 'flowchart TD\nA["Valid"]'
            )
            sequence = "sequenceDiagram\nparticipant A as App"
            return response_model.model_validate(
                {
                    "system_overview": "A test service.",
                    "data_flow_description": "A single component.",
                    "mermaid_architecture_diagram": diagram,
                    "mermaid_sequence_diagram": sequence,
                    "has_public_api": False,
                }
            )

    client = RepairClient()
    result = system_architect_node(
        initial_state(_scan_result()),
        client,
        Settings(provider="gemini"),
    )

    assert result["errors"] == []
    assert result["blueprint"] is not None
    assert len(client.prompts) == 2
    assert "Validation error:" in client.prompts[1]


def test_graph_honors_synthesis_model_override() -> None:
    client = FakeGeminiClient()
    graph = build_graph(
        client,
        Settings(provider="gemini"),
        synthesis_model="gemini-custom-reasoning",
    )

    graph.invoke(initial_state(_scan_result()))

    assert client.models == ["gemini-3.8-flash", "gemini-custom-reasoning"]
