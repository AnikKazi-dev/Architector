# Copilot Instructions

- Use strict type hints for all Python functions and public interfaces.
- Represent agent workflow state and structured agent outputs with Pydantic v2 models.
- Do not add placeholder implementations, TODO functions, or silent fallback behavior.
- Keep modules focused and single-responsibility; prefer small, composable components.
- Use Rich for user-facing terminal output; do not use raw `print()`.
- Add pytest unit tests for non-LLM utilities, including parsing and filesystem behavior.
- Preserve the project's Python 3.11+ support and Ruff formatting/lint conventions.
