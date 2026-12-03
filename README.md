# Architector

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyPI](https://img.shields.io/pypi/v/architector.svg)](https://pypi.org/project/architector/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![AI Providers](https://img.shields.io/badge/AI-OpenAI%20%7C%20Gemini%20%7C%20OpenRouter-412991.svg)](#choose-an-ai-provider)

Architector scans a local or GitHub repository and creates one evidence-grounded
`ARCHITECTURE.md` file. It uses a multi-agent LangGraph workflow to explain the
repository structure, technologies, modules, data flow, setup, and detected
interfaces, with validated Mermaid architecture and sequence diagrams.

The scanner follows `.gitignore`, skips common generated and binary files,
prioritizes project manifests, and splits large source files into line-aware
chunks. The repository contents are sent to the AI provider you choose; review
the files included in a dry run and avoid analyzing secrets or sensitive code.

## What it creates

The CLI writes **only `ARCHITECTURE.md`** to the selected output directory. It
includes:

- Executive summary and technology stack.
- Mermaid architecture and sequence diagrams.
- Core modules, file-by-file analysis, and detected API/CLI interfaces.
- Data-flow explanation and setup/deployment guidance.

Any older `API_SPEC.md` in that output directory is removed after a successful
generation.

### Example architecture diagram

The following is an example diagram from an analyzed video-player repository:

![Example architecture diagram generated from repository analysis](assets/screenshots/Architecture%20Diagram.png)

## Requirements

- Python 3.11 or newer.
- Git installed if you want to analyze a GitHub URL.
- An API key from the AI provider you select. Provider usage limits and charges
  depend on your account and chosen model.

## Install

Install Architector into the active Python environment:

```shell
python -m pip install architector
```

Or install it as an isolated command-line tool with `uv`:

```shell
uv tool install architector
```

Check that the command is available:

```shell
architector --help
architector analyze --help
```

## Choose an AI provider

Architector supports OpenAI, Gemini, and OpenRouter. Select a provider using
`--provider` or `ARCHITECTOR_PROVIDER`, and set the matching key:

| Provider | Provider selection | API key environment variable |
| --- | --- | --- |
| OpenAI | `openai` | `OPENAI_API_KEY` |
| Gemini | `gemini` | `GEMINI_API_KEY` |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` |

If you do not explicitly select a provider, Architector chooses a provider
based on available keys (OpenAI first, then Gemini, then OpenRouter); with no
configured key it defaults to OpenAI.

### PowerShell setup (OpenRouter)

Set the key in the current PowerShell session. Replace the placeholder locally;
never paste a real key into source code, screenshots, or chat:

```powershell
$env:OPENROUTER_API_KEY = "your-openrouter-api-key"
$env:ARCHITECTOR_PROVIDER = "openrouter"
```

The OpenRouter default model is `openai/gpt-4o-mini`, which may require credits.
To try OpenRouter's free-model router instead, set both model overrides:

```powershell
$env:ARCHITECTOR_FILE_ANALYSIS_MODEL = "openrouter/free"
$env:ARCHITECTOR_SYNTHESIS_MODEL = "openrouter/free"
```

Free models can have stricter rate limits, variable availability, and different
quality. Confirm that the selected model supports structured JSON output, which
Architector needs.

### Other provider examples

PowerShell with OpenAI:

```powershell
$env:OPENAI_API_KEY = "your-openai-api-key"
$env:ARCHITECTOR_PROVIDER = "openai"
```

PowerShell with Gemini:

```powershell
$env:GEMINI_API_KEY = "your-gemini-api-key"
$env:ARCHITECTOR_PROVIDER = "gemini"
```

On macOS/Linux, use `export` in your shell:

```sh
export OPENROUTER_API_KEY="your-openrouter-api-key"
export ARCHITECTOR_PROVIDER="openrouter"
```

You can also put settings in a `.env` file in the directory where you run the
command:

```dotenv
ARCHITECTOR_PROVIDER=openrouter
OPENROUTER_API_KEY=your-openrouter-api-key
ARCHITECTOR_FILE_ANALYSIS_MODEL=openrouter/free
ARCHITECTOR_SYNTHESIS_MODEL=openrouter/free
```

`.env` files are ignored by Git. Keep real credentials out of committed files.

### Model selection

Defaults are `gpt-4o-mini` for OpenAI, `gemini-3.8-flash` for Gemini, and
`openai/gpt-4o-mini` for OpenRouter. Set
`ARCHITECTOR_FILE_ANALYSIS_MODEL` and `ARCHITECTOR_SYNTHESIS_MODEL` to override
the two pipeline stages independently. The `--model` option overrides only the
architectural synthesis model for one run.

OpenRouter's available models, structured-output support, pricing, and limits
vary. Check the provider/model details before running a large repository.

## Analyze a repository

### GitHub repository

Pass the repository's HTTPS URL directly:

```powershell
architector analyze https://github.com/owner/repository --provider openrouter
```

Architector shallow-clones the repository without submodules into a temporary
directory, scans it, generates the document, then removes the temporary clone.
Public repositories need no GitHub credentials. For a private repository,
configure Git authentication first; SSH URLs such as
`git@github.com:owner/repository.git` are also accepted.

### Local repository

Pass a local path instead:

```powershell
architector analyze .
architector analyze "C:\path\to\local\repository" --provider openrouter
```

### Choose the output folder

By default, the document is written to `.\docs\architector\ARCHITECTURE.md`
relative to the directory where you run the command. Change that with
`--output-dir` or its short form `-o`:

```powershell
architector analyze https://github.com/owner/repository `
  --provider openrouter `
  --output-dir "C:\Users\you\Documents\repository-docs"
```

### Preview files first

Use `--dry-run` to list scanned files, character counts, and estimated chunks
without calling an AI API. A GitHub URL is still cloned temporarily so its
files can be scanned:

```powershell
architector analyze https://github.com/owner/repository --dry-run
```

### Pass a key for one run

`--api-key` accepts the key for the selected provider. Environment variables or
a local `.env` file are generally safer because command-line arguments can be
saved in shell history:

```powershell
architector analyze https://github.com/owner/repository `
  --provider openrouter `
  --api-key "your-openrouter-api-key"
```

## Complete example (PowerShell)

This example uses the OpenRouter free-model router. It still requires a valid
OpenRouter API key and is subject to OpenRouter's free usage limits.

```powershell
cd "C:\path\to\your\working-directory"
$env:OPENROUTER_API_KEY = "your-openrouter-api-key"
$env:ARCHITECTOR_PROVIDER = "openrouter"
$env:ARCHITECTOR_FILE_ANALYSIS_MODEL = "openrouter/free"
$env:ARCHITECTOR_SYNTHESIS_MODEL = "openrouter/free"

architector analyze https://github.com/owner/repository `
  --output-dir ".\docs\architector"
```

When it completes, open:

```text
.\docs\architector\ARCHITECTURE.md
```

## Options

```text
architector analyze [REPOSITORY_PATH_OR_GITHUB_URL]
  --output-dir, -o PATH
  --provider [openai|gemini|openrouter]
  --api-key TEXT
  --model TEXT
  --dry-run
```

Get descriptions and defaults directly from the CLI:

```powershell
architector analyze --help
```

## Troubleshooting

- **`git` not found:** Install Git and reopen the terminal. Git is only needed
  for GitHub URLs; local paths do not require a clone.
- **Clone/access error:** Check the repository URL. For private repositories,
  verify Git HTTPS or SSH credentials in the same terminal.
- **401 / invalid API key:** Confirm `--provider` matches the key's provider
  and that the correct environment variable is set.
- **402 / insufficient credits or in-flight budget:** Wait for pending requests
  to finish, check the selected model's pricing, or add provider credits.
- **429 / rate limit:** Wait for the provider's retry window. Free models may
  have lower request limits.
- **Model rejects structured output:** Select a model/provider combination
  that supports JSON Schema structured outputs.
- **No output after `--dry-run`:** This is expected; dry-run only scans. Run
  again without `--dry-run` and configure a provider key to generate the
  architecture document.

## Development

```shell
git clone https://github.com/AnikKazi-dev/Architector.git
cd Architector
python -m venv .venv
```

Activate the virtual environment on PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Then install development dependencies and run checks:

```shell
python -m pip install -e ".[dev]"
python -m ruff check .
python -m pytest
python -m build
```

## License

Architector is distributed under the MIT License. See [LICENSE](LICENSE).
