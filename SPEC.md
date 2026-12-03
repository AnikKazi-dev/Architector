# Architector Specification

## Purpose

Architector is an open-source, PyPI-installable Python CLI that scans a local Git
repository and uses a multi-agent workflow powered by OpenAI, Gemini, or
OpenRouter to produce an architecture document with Mermaid.js diagrams.

## Architecture

- `architector.cli` exposes the `architector` Typer application and presents
  progress and results through Rich.
- `architector.config` loads validated provider credentials, model selection,
  file-size limits, and ignored patterns. OpenAI, Gemini, and OpenRouter are
  selected with `--provider` or `ARCHITECTOR_PROVIDER`.
- `architector.scanner` applies `.gitignore` rules and smart exclusions, discovers
  project manifests, builds a directory tree, and chunks source text with line
  metadata.
- `architector.repository` accepts local repository paths or GitHub HTTPS/SSH
  URLs. GitHub repositories are shallow-cloned without submodules into a
  temporary directory, and the temporary clone is removed after documentation
  generation completes.
- `architector.llm` provides structured-output clients for the official
  `google-genai` and OpenAI SDKs. The OpenAI-compatible client also supports
  OpenRouter; responses are validated with Pydantic and transient errors use
  bounded retries.
- `architector.graph` connects the code analyst, system architect, and technical
  writer LangGraph nodes. Pydantic v2 models define structured agent outputs;
  `ArchitectorState` carries scan context, results, generated Markdown, and errors.
- `architector.mermaid` validates the constrained raw diagram syntax before
  diagrams are included in output documents.
- Generated artifacts are written beneath the selected output directory.

## CLI

```text
architector analyze <repo_path_or_github_url>
```

The repository argument defaults to the current directory and can be either a
local directory or a GitHub repository URL. Git is required for URL inputs.
Remote clones are temporary and are cleaned up after documentation is generated.
The analyze command supports
`--output-dir` / `-o` (default `./docs/architector`), `--provider`, `--api-key`,
`--model`, and `--dry-run`. Dry run scans and reports repository context without
invoking an LLM provider. Provider keys are read from `OPENAI_API_KEY`,
`GEMINI_API_KEY`, and `OPENROUTER_API_KEY`.

## LangGraph state schema

The graph state is a `TypedDict` containing:

- `repo_path`: local repository path.
- `directory_tree`: included repository structure.
- `manifest_contents`: detected manifest paths and their text.
- `file_chunks`: source chunks with relative path, line range, text, and priority.
- `file_analyses`: structured `FileAnalysis` results.
- `blueprint`: validated `ArchitectureBlueprint` or `None` until synthesized.
- `generated_markdown`: architecture document content.
- `errors`: explicit agent errors surfaced by the CLI.
- `warnings`: non-fatal model output issues, such as out-of-batch file analyses
  that are discarded and reported to the user.

The graph executes `code_analyst -> system_architect -> technical_writer -> END`.
The code analyst batches small file chunks while preserving their boundaries.
The system architect uses repository manifests and analysis results to create a
blueprint; both Mermaid diagrams are validated before writing. The technical
writer renders the blueprint and findings into a single Markdown architecture
document. Detected API, CLI, and HTTP interfaces appear in the file-by-file
analysis section; no separate API specification is generated.

## Output artifacts

- `ARCHITECTURE.md`: system overview and Mermaid.js architecture diagrams.
