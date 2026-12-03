"""LangGraph assembly for the three-stage documentation pipeline."""

from functools import partial

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from architector.agents import (
    code_analyst_node,
    system_architect_node,
    technical_writer_node,
)
from architector.config import Settings
from architector.llm import StructuredOutputClient
from architector.scanner import ScanResult
from architector.state import ArchitectorState


def build_graph(
    client: StructuredOutputClient,
    settings: Settings,
    synthesis_model: str | None = None,
) -> CompiledStateGraph:
    """Build the code-analysis, architecture, and technical-writing workflow."""
    graph = StateGraph(ArchitectorState)
    graph.add_node(
        "code_analyst",
        partial(code_analyst_node, client=client, settings=settings),
    )
    graph.add_node(
        "system_architect",
        partial(
            system_architect_node,
            client=client,
            settings=settings,
            synthesis_model=synthesis_model,
        ),
    )
    graph.add_node("technical_writer", technical_writer_node)
    graph.add_edge(START, "code_analyst")
    graph.add_edge("code_analyst", "system_architect")
    graph.add_edge("system_architect", "technical_writer")
    graph.add_edge("technical_writer", END)
    return graph.compile()


def initial_state(scan: ScanResult) -> ArchitectorState:
    """Create the validated workflow input from a completed repository scan."""
    return {
        "repo_path": str(scan.repository_path),
        "directory_tree": scan.directory_tree,
        "manifest_contents": scan.manifest_contents,
        "file_chunks": scan.file_chunks,
        "file_analyses": [],
        "blueprint": None,
        "generated_markdown": "",
        "errors": [],
        "warnings": [],
    }
