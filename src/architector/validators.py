"""Deterministic cleanup for common Mermaid formatting errors from LLM output."""

import re
from typing import Literal

from architector.mermaid import (
    FLOWCHART_EDGE,
    FLOWCHART_HEADER,
    FLOWCHART_NODE,
    SEQUENCE_HEADER,
    SEQUENCE_MESSAGE,
    SEQUENCE_PARTICIPANT,
    validate_architecture_diagram,
    validate_sequence_diagram,
)

DiagramType = Literal["architecture", "sequence"]
FLOWCHART_NODE_START = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_]*)\s*(\[|\()")
FLOWCHART_LABEL_CHARS = str.maketrans(
    {
        '"': "#34;",
        "(": "#40;",
        ")": "#41;",
        "[": "#91;",
        "]": "#93;",
        "{": "#123;",
        "}": "#125;",
        "|": "#124;",
    }
)
FENCE_LINE = re.compile(r"^\s*```(?:mermaid)?\s*$", re.IGNORECASE)
GRAPH_HEADER = re.compile(r"^\s*graph\s+(TB|TD|BT|RL|LR)\s*$", re.IGNORECASE)
FLOWCHART_WORD_HEADER = re.compile(r"^\s*flowchart(?:\s+(TB|TD|BT|RL|LR))?\s*$", re.I)
SEQUENCE_WORD_HEADER = re.compile(r"^\s*sequence\s*diagram\s*$", re.I)


def sanitize_mermaid_diagram(diagram: str, diagram_type: DiagramType) -> str:
    """Clean common Mermaid wrappers, headers, and unsafe characters in labels.

    The sanitized output is validated against Architector's supported Mermaid
    subset. Invalid content raises ``ValueError`` so it is never silently
    written to generated documentation.
    """
    lines = _strip_code_fence(diagram)
    if diagram_type == "architecture":
        cleaned = _sanitize_flowchart(lines)
        validate_architecture_diagram(cleaned)
        return cleaned

    cleaned = _sanitize_sequence(lines)
    validate_sequence_diagram(cleaned)
    return cleaned


def sanitize_architecture_diagrams(architecture: str, sequence: str) -> tuple[str, str]:
    """Sanitize and validate architecture and sequence diagram fields."""
    return (
        sanitize_mermaid_diagram(architecture, "architecture"),
        sanitize_mermaid_diagram(sequence, "sequence"),
    )


def _strip_code_fence(diagram: str) -> list[str]:
    """Remove Markdown fences and blank lines while retaining diagram source."""
    return [
        line.strip()
        for line in diagram.strip().splitlines()
        if line.strip() and not FENCE_LINE.fullmatch(line)
    ]


def _sanitize_flowchart(lines: list[str]) -> str:
    """Normalize flowchart headers and convert inline nodes to safe quoted labels."""
    content = list(lines)
    header_index = next(
        (
            index
            for index, line in enumerate(content)
            if FLOWCHART_HEADER.fullmatch(line)
            or GRAPH_HEADER.fullmatch(line)
            or FLOWCHART_WORD_HEADER.fullmatch(line)
        ),
        None,
    )
    if header_index is None:
        content.insert(0, "flowchart TD")
    else:
        match = (
            FLOWCHART_HEADER.fullmatch(content[header_index])
            or GRAPH_HEADER.fullmatch(content[header_index])
            or FLOWCHART_WORD_HEADER.fullmatch(content[header_index])
        )
        direction = match.group(1) if match and match.lastindex else "TD"
        content[header_index] = f"flowchart {direction.upper()}"

    header = content[header_index] if header_index is not None else "flowchart TD"
    body = content[header_index + 1 :] if header_index is not None else content
    normalized = [header]
    for line in body:
        if line.casefold().startswith(("flowchart", "graph ")):
            continue
        normalized.extend(_normalize_flowchart_line(line))

    declared = {
        match.group(1) for line in normalized[1:] if (match := FLOWCHART_NODE.fullmatch(line))
    }
    referenced: set[str] = set()
    for line in normalized[1:]:
        if match := FLOWCHART_EDGE.fullmatch(line):
            referenced.update(match.groups())
    inferred_declarations = [
        f'{node_id}["{_escape_flowchart_label(node_id)}"]'
        for node_id in sorted(referenced - declared)
    ]
    edge_index = next(
        (
            index
            for index, line in enumerate(normalized[1:], start=1)
            if FLOWCHART_EDGE.fullmatch(line)
        ),
        len(normalized),
    )
    normalized[edge_index:edge_index] = inferred_declarations
    return "\n".join(normalized)


def _normalize_flowchart_line(line: str) -> list[str]:
    """Quote inline node labels and split inline declarations from their edges."""
    declarations: list[str] = []
    replacements: list[tuple[int, int, str]] = []
    last_end = 0
    for match in FLOWCHART_NODE_START.finditer(line):
        if match.start() < last_end:
            continue
        closing = "]" if match.group(2) == "[" else ")"
        end = _find_matching_delimiter(line, match.end() - 1, match.group(2), closing)
        if end is None:
            continue
        node_id = match.group(1)
        label = line[match.end() : end].strip()
        if len(label) >= 2 and label[0] == label[-1] == '"':
            label = label[1:-1]
        declarations.append(f'{node_id}["{_escape_flowchart_label(label)}"]')
        replacements.append((match.start(), end + 1, node_id))
        last_end = end + 1

    replaced = line
    for start, end, node_id in reversed(replacements):
        replaced = replaced[:start] + node_id + replaced[end:]

    if not declarations:
        return [line]

    if FLOWCHART_EDGE.fullmatch(replaced.strip()):
        return declarations + [replaced.strip()]
    if not replaced.strip() or replaced.strip() == declarations[0].split("[", maxsplit=1)[0]:
        return declarations
    return declarations + [replaced.strip()]


def _find_matching_delimiter(
    line: str,
    opening_index: int,
    opening: str,
    closing: str,
) -> int | None:
    """Find the matching node-label delimiter while respecting nested labels/quotes."""
    depth = 1
    in_quote = False
    escaped = False
    for index in range(opening_index + 1, len(line)):
        character = line[index]
        if character == '"' and not escaped:
            in_quote = not in_quote
        elif not in_quote:
            if character == opening:
                depth += 1
            elif character == closing:
                depth -= 1
                if depth == 0:
                    return index
        if character == "\\" and not escaped:
            escaped = True
        else:
            escaped = False
    return None


def _escape_flowchart_label(label: str) -> str:
    """Escape Mermaid-sensitive punctuation in quoted node labels."""
    return label.translate(FLOWCHART_LABEL_CHARS)


def _sanitize_sequence(lines: list[str]) -> str:
    """Normalize sequence headers and quoted participant aliases."""
    content = list(lines)
    header_index = next(
        (
            index
            for index, line in enumerate(content)
            if SEQUENCE_HEADER.fullmatch(line) or SEQUENCE_WORD_HEADER.fullmatch(line)
        ),
        None,
    )
    if header_index is None:
        content.insert(0, "sequenceDiagram")
    else:
        content[header_index] = "sequenceDiagram"

    header = content[header_index] if header_index is not None else "sequenceDiagram"
    body = content[header_index + 1 :] if header_index is not None else content
    normalized = [header]
    for line in body:
        participant = SEQUENCE_PARTICIPANT.fullmatch(line)
        if participant:
            alias = participant.group(2).strip()
            if len(alias) >= 2 and alias[0] == alias[-1] == '"':
                alias = alias[1:-1]
            normalized.append(f"participant {participant.group(1)} as {alias}")
        elif SEQUENCE_MESSAGE.fullmatch(line):
            normalized.append(line)
        elif line.casefold() == "sequencediagram":
            continue
        else:
            normalized.append(line)
    declared = {
        match.group(1) for line in normalized[1:] if (match := SEQUENCE_PARTICIPANT.fullmatch(line))
    }
    referenced: set[str] = set()
    for line in normalized[1:]:
        if match := SEQUENCE_MESSAGE.fullmatch(line):
            referenced.update((match.group(1), match.group(2)))
    normalized[1:1] = [f"participant {name} as {name}" for name in sorted(referenced - declared)]
    return "\n".join(normalized)
