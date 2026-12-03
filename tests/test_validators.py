"""Tests for deterministic Mermaid cleanup."""

import pytest

from architector.validators import (
    sanitize_architecture_diagrams,
    sanitize_mermaid_diagram,
)


def test_sanitizer_removes_markdown_fences_and_normalizes_headers() -> None:
    architecture = """```mermaid
graph TD
A[Scanner] --> B[Code Analyst]
```"""
    sequence = """```mermaid
sequence diagram
participant A as "Scanner"
participant B as "Code Analyst"
A->>B: Analyze repository
```"""

    sanitized_architecture, sanitized_sequence = sanitize_architecture_diagrams(
        architecture,
        sequence,
    )

    assert sanitized_architecture.startswith("flowchart TD\n")
    assert 'A["Scanner"]' in sanitized_architecture
    assert 'B["Code Analyst"]' in sanitized_architecture
    assert "```" not in sanitized_architecture
    assert sanitized_sequence.startswith("sequenceDiagram\n")
    assert "participant A as Scanner" in sanitized_sequence
    assert "```" not in sanitized_sequence


def test_sanitizer_escapes_mermaid_sensitive_node_label_characters() -> None:
    diagram = 'flowchart TD\nA[API (v2) [public] | "stable"]'

    result = sanitize_mermaid_diagram(diagram, "architecture")

    assert result == 'flowchart TD\nA["API #40;v2#41; #91;public#93; #124; #34;stable#34;"]'


def test_sanitizer_adds_expected_header_when_missing() -> None:
    result = sanitize_mermaid_diagram('A["Scanner"]', "architecture")

    assert result == 'flowchart TD\nA["Scanner"]'


def test_sanitizer_declares_nodes_implicit_in_edges() -> None:
    result = sanitize_mermaid_diagram("flowchart TD\nA --> B", "architecture")

    assert result == 'flowchart TD\nA["A"]\nB["B"]\nA --> B'


def test_sanitizer_declares_sequence_participants_implicit_in_messages() -> None:
    result = sanitize_mermaid_diagram(
        "sequenceDiagram\nClient->>Server: Request",
        "sequence",
    )

    assert "participant Client as Client" in result
    assert "participant Server as Server" in result
    assert result.endswith("Client->>Server: Request")


def test_sanitizer_rejects_malformed_diagram_content() -> None:
    with pytest.raises(ValueError, match="Invalid architecture diagram"):
        sanitize_mermaid_diagram(
            "flowchart TD\nnot a Mermaid statement",
            "architecture",
        )
