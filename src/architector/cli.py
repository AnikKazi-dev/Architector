"""Command-line interface for Architector."""

from pathlib import Path
from typing import Annotated

import typer
from google.genai.errors import APIError as GeminiAPIError
from openai import APIError as OpenAIAPIError
from pydantic import SecretStr
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from architector.config import Provider, Settings
from architector.graph import build_graph, initial_state
from architector.llm import create_llm_client
from architector.repository import repository_directory
from architector.scanner import ScanResult, scan_repository

app = typer.Typer(
    name="architector",
    help="Generate technical documentation for a local or GitHub repository.",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def main() -> None:
    """Run Architector commands."""


@app.command()
def analyze(
    repo_path: Annotated[
        str,
        typer.Argument(
            help="Local repository path or GitHub HTTPS/SSH repository URL.",
        ),
    ] = ".",
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            "-o",
            help="Directory where generated Markdown artifacts are written.",
        ),
    ] = Path("./docs/architector"),
    provider: Annotated[
        Provider | None,
        typer.Option(
            "--provider",
            help="LLM provider: openai, gemini, or openrouter.",
        ),
    ] = None,
    api_key: Annotated[
        str | None,
        typer.Option(
            "--api-key",
            help="API key for the selected provider. Defaults to its provider-specific env var.",
            prompt=False,
            hide_input=True,
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Override the architectural synthesis model."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Scan and summarize repository context without calling an LLM provider.",
        ),
    ] = False,
) -> None:
    """Analyze a repository and write architecture and API documentation."""
    settings = (
        Settings.from_env(provider=provider) if provider is not None else Settings.from_env()
    )
    if api_key:
        settings.api_key = SecretStr(api_key)

    if not dry_run and settings.api_key is None:
        key_env_var = {
            "openai": "OPENAI_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
        }[settings.provider]
        console.print(
            Panel(
                f"Provide [bold]--api-key[/bold] or set [bold]{key_env_var}[/bold] "
                "in the environment or .env file.",
                title=f"{settings.provider.title()} API key required",
                border_style="red",
            )
        )
        raise typer.Exit(code=2)

    try:
        with repository_directory(repo_path) as local_repo_path:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
                transient=True,
            ) as progress:
                task_id = progress.add_task("Scanning repository files...", total=None)
                scan = scan_repository(local_repo_path, settings)
                progress.update(task_id, description="Repository scan complete")

            if dry_run:
                _render_scan_summary(scan, repo_path)
                return

            _generate_documentation(scan, settings, output_dir, model)
    except (OSError, ValueError) as error:
        console.print(
            Panel(
                f"[red]{error}[/red]",
                title="Repository preparation failed",
                border_style="red",
            )
        )
        raise typer.Exit(code=1) from error


def _generate_documentation(
    scan: ScanResult,
    settings: Settings,
    output_dir: Path,
    synthesis_model: str | None,
) -> None:
    """Run the agent graph and write generated documentation artifacts."""
    try:
        client = create_llm_client(
            settings,
            on_model_fallback=_report_model_fallback,
        )
        workflow = build_graph(client, settings, synthesis_model=synthesis_model)
        current_state = initial_state(scan)
        agent_names = {
            "code_analyst": "Running code analyst",
            "system_architect": "Running system architect",
            "technical_writer": "Running technical writer",
        }
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=False,
        ) as progress:
            task_id = progress.add_task(agent_names["code_analyst"], total=None)
            for update in workflow.stream(current_state, stream_mode="updates"):
                for node_name, node_update in update.items():
                    current_state.update(node_update)
                    if current_state["errors"]:
                        progress.update(task_id, description=f"{node_name} reported an error")
                    elif node_name == "code_analyst":
                        progress.update(task_id, description=agent_names["system_architect"])
                    elif node_name == "system_architect":
                        progress.update(task_id, description=agent_names["technical_writer"])
                    else:
                        progress.update(task_id, description="Writing documentation files")
        if current_state["errors"]:
            raise ValueError("\n".join(current_state["errors"]))
        if not current_state["generated_markdown"]:
            raise ValueError("Technical writer produced no architecture document")

        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "ARCHITECTURE.md").write_text(
            current_state["generated_markdown"].rstrip() + "\n",
            encoding="utf-8",
        )
        stale_api_spec = output_dir / "API_SPEC.md"
        if stale_api_spec.exists():
            stale_api_spec.unlink()
    except (GeminiAPIError, OpenAIAPIError, OSError, ValueError) as error:
        console.print(Panel(f"[red]{error}[/red]", title="Analysis failed", border_style="red"))
        raise typer.Exit(code=1) from error

    if current_state["warnings"]:
        console.print(
            Panel(
                "\n".join(current_state["warnings"]),
                title="Analysis warnings",
                border_style="yellow",
            )
        )
    console.print(
        Panel(
            f"Documentation written to [bold]{output_dir.resolve()}[/bold]\n"
            "- ARCHITECTURE.md",
            title="Analysis complete",
            border_style="green",
        )
    )


def _render_scan_summary(scan: ScanResult, repository_reference: str) -> None:
    """Render files and aggregate scanner metrics for dry-run mode."""
    table = Table(title=f"Repository scan: {repository_reference}")
    table.add_column("File", style="cyan", overflow="fold")
    table.add_column("Priority", justify="center")
    table.add_column("Characters", justify="right")
    table.add_column("Chunks", justify="right")
    chunks_by_file: dict[str, int] = {}
    for chunk in scan.file_chunks:
        chunks_by_file[chunk.relative_path] = chunks_by_file.get(chunk.relative_path, 0) + 1
    for relative_path in scan.included_files:
        char_count = scan.file_character_counts[relative_path]
        table.add_row(
            relative_path,
            "yes" if relative_path in scan.priority_files else "",
            str(char_count),
            str(chunks_by_file[relative_path]),
        )
    console.print(table)
    console.print(
        Panel(
            f"Files: {len(scan.included_files)} | "
            f"Characters: {scan.total_characters:,} | "
            f"Estimated chunks: {scan.chunk_count}",
            title="Dry-run summary",
            border_style="cyan",
        )
    )
    console.print(scan.directory_tree)


def _report_model_fallback(primary_model: str, fallback_model: str) -> None:
    """Tell users when a busy Gemini model is replaced by the configured fallback."""
    console.print(
        Panel(
            f"[bold]{primary_model}[/bold] remained unavailable after retries. "
            f"Retrying with [bold]{fallback_model}[/bold].",
            title="Switching Gemini model",
            border_style="yellow",
        )
    )


if __name__ == "__main__":
    app()
