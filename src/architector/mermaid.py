"""Validation for the constrained Mermaid syntax emitted by architecture agents."""

import re

FLOWCHART_HEADER = re.compile(r"^flowchart (?:TB|TD|BT|RL|LR)$")
SEQUENCE_HEADER = re.compile(r"^sequenceDiagram$")
FLOWCHART_NODE = re.compile(r'^([A-Za-z][A-Za-z0-9_]*)\["([^"\n]*)"\]$')
FLOWCHART_EDGE = re.compile(
    r'^([A-Za-z][A-Za-z0-9_]*)\s*(?:--\s*"[^"\n]+"\s*-->|-->|-.->|==>|--o|--x|---)'
    r"\s*([A-Za-z][A-Za-z0-9_]*)$"
)
SEQUENCE_PARTICIPANT = re.compile(r"^participant ([A-Za-z][A-Za-z0-9_]*) as (.+)$")
SEQUENCE_MESSAGE = re.compile(
    r"^([A-Za-z][A-Za-z0-9_]*)\s*(?:->>|-->>|->|-->|-x|--x)\s*"
    r"([A-Za-z][A-Za-z0-9_]*):\s*(\S.*)$"
)


def validate_architecture_diagram(diagram: str) -> None:
    """Reject flowcharts outside the quoted-label, declared-node subset."""
    lines = _nonempty_lines(diagram)
    if not lines or not FLOWCHART_HEADER.fullmatch(lines[0]):
        raise ValueError(
            "Architecture diagram must start with `flowchart TD` (or a valid direction)"
        )

    declared: set[str] = set()
    referenced: set[str] = set()
    for line in lines[1:]:
        if match := FLOWCHART_NODE.fullmatch(line):
            declared.add(match.group(1))
        elif match := FLOWCHART_EDGE.fullmatch(line):
            referenced.update(match.groups())
        else:
            raise ValueError(
                f"Invalid architecture diagram line {line!r}; "
                "use quoted node labels and simple edges"
            )
    missing = referenced - declared
    if missing:
        raise ValueError(
            f"Architecture diagram edges reference undeclared nodes: {sorted(missing)}"
        )
    if not declared:
        raise ValueError("Architecture diagram must declare at least one node")


def validate_sequence_diagram(diagram: str) -> None:
    """Reject sequence diagrams without descriptive participant aliases or declared actors."""
    lines = _nonempty_lines(diagram)
    if not lines or not SEQUENCE_HEADER.fullmatch(lines[0]):
        raise ValueError("Sequence diagram must start with `sequenceDiagram`")

    participants: set[str] = set()
    referenced: set[str] = set()
    for line in lines[1:]:
        if match := SEQUENCE_PARTICIPANT.fullmatch(line):
            participants.add(match.group(1))
        elif match := SEQUENCE_MESSAGE.fullmatch(line):
            referenced.update((match.group(1), match.group(2)))
        else:
            raise ValueError(
                f"Invalid sequence diagram line {line!r}; "
                "use participant aliases and valid messages"
            )
    missing = referenced - participants
    if missing:
        raise ValueError(
            f"Sequence diagram messages reference undeclared participants: {sorted(missing)}"
        )
    if not participants:
        raise ValueError("Sequence diagram must declare at least one participant")


def validate_blueprint_diagrams(architecture: str, sequence: str) -> None:
    """Validate both raw diagram strings before they are embedded in Markdown."""
    if "```" in architecture or "```" in sequence:
        raise ValueError("Mermaid diagram fields must not include Markdown code fences")
    validate_architecture_diagram(architecture)
    validate_sequence_diagram(sequence)


def _nonempty_lines(diagram: str) -> list[str]:
    """Normalize whitespace and reject empty diagram strings."""
    return [line.strip() for line in diagram.strip().splitlines() if line.strip()]
