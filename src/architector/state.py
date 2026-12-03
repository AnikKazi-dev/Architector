"""Structured agent outputs and shared LangGraph state."""

from typing import TypedDict

from pydantic import BaseModel, ConfigDict, Field

from architector.scanner import FileChunk


def gemini_response_schema_extra(schema: dict[str, object]) -> None:
    """Remove JSON Schema keywords unsupported by the Gemini Developer API."""

    def remove_additional_properties(value: object) -> None:
        if isinstance(value, dict):
            value.pop("additionalProperties", None)
            for nested in value.values():
                remove_additional_properties(nested)
        elif isinstance(value, list):
            for nested in value:
                remove_additional_properties(nested)

    remove_additional_properties(schema)


class FileAnalysis(BaseModel):
    """Verified findings for a repository file."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra=gemini_response_schema_extra,
    )

    file_path: str
    role_summary: str
    key_components: list[str] = Field(default_factory=list)
    dependencies_and_imports: list[str] = Field(default_factory=list)
    exposed_interfaces: list[str] = Field(default_factory=list)


class ArchitectureBlueprint(BaseModel):
    """Structured system overview and validated Mermaid diagrams."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra=gemini_response_schema_extra,
    )

    system_overview: str
    tech_stack: list[str] = Field(default_factory=list)
    core_modules: list[str] = Field(default_factory=list)
    data_flow_description: str
    mermaid_architecture_diagram: str
    mermaid_sequence_diagram: str
    has_public_api: bool


class ArchitectorState(TypedDict):
    """State passed between the three documentation agents."""

    repo_path: str
    directory_tree: str
    manifest_contents: dict[str, str]
    file_chunks: list[FileChunk]
    file_analyses: list[FileAnalysis]
    blueprint: ArchitectureBlueprint | None
    generated_markdown: str
    errors: list[str]
    warnings: list[str]
