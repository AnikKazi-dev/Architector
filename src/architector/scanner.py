"""Repository discovery, filtering, and source chunking."""

from collections.abc import Iterator
from pathlib import Path

from pathspec import GitIgnoreSpec
from pydantic import BaseModel, ConfigDict, Field

from architector.config import Settings

LOCKFILES = {
    "package-lock.json",
    "uv.lock",
    "poetry.lock",
    "yarn.lock",
}
MANIFEST_FILES = {
    "pyproject.toml",
    "requirements.txt",
    "package.json",
    "dockerfile",
    "docker-compose.yml",
    "cargo.toml",
    "go.mod",
}
DEFAULT_IGNORED_DIRECTORIES = {
    ".git",
    "venv",
    ".venv",
    "node_modules",
    "__pycache__",
    "dist",
    "build",
}
BINARY_SUFFIXES = {
    ".7z",
    ".a",
    ".avif",
    ".bin",
    ".bmp",
    ".class",
    ".dll",
    ".dylib",
    ".exe",
    ".gif",
    ".heic",
    ".heif",
    ".ico",
    ".jpeg",
    ".jpg",
    ".pdf",
    ".png",
    ".so",
    ".svg",
    ".tif",
    ".tiff",
    ".zip",
}


class FileChunk(BaseModel):
    """A source-file excerpt with its original repository location."""

    model_config = ConfigDict(extra="forbid")

    relative_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    content: str
    high_priority: bool = False


class ScanResult(BaseModel):
    """Repository context collected for dry-run reporting or analysis."""

    model_config = ConfigDict(extra="forbid")

    repository_path: Path
    directory_tree: str
    included_files: list[str]
    priority_files: list[str]
    manifest_contents: dict[str, str]
    file_chunks: list[FileChunk]
    file_character_counts: dict[str, int]
    total_characters: int = Field(ge=0)

    @property
    def chunk_count(self) -> int:
        """Return the number of source chunks."""
        return len(self.file_chunks)


def scan_repository(repo_path: Path | str, settings: Settings | None = None) -> ScanResult:
    """Scan a repository, respecting ignore rules and chunking supported text files."""
    root = Path(repo_path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Repository path is not a directory: {root}")

    config = settings or Settings.from_env()
    gitignore_specs = _load_gitignore_specs(root)
    configured_spec = GitIgnoreSpec.from_lines(config.ignored_patterns)
    included: list[str] = []
    priority: list[str] = []
    manifest_contents: dict[str, str] = {}
    chunks: list[FileChunk] = []
    file_character_counts: dict[str, int] = {}
    total_characters = 0

    for path in _walk_files(root):
        relative = path.relative_to(root).as_posix()
        if _is_ignored(path, relative, root, gitignore_specs, configured_spec):
            continue
        if path.name.lower() in LOCKFILES or path.suffix.lower() in BINARY_SUFFIXES:
            continue
        try:
            if path.stat().st_size > config.max_file_size_bytes:
                continue
            raw_content = path.read_bytes()
        except OSError as error:
            raise OSError(f"Unable to read repository file {relative}: {error}") from error
        if b"\x00" in raw_content:
            continue

        content = raw_content.decode("utf-8-sig", errors="replace")
        is_priority = path.name.lower() in MANIFEST_FILES
        included.append(relative)
        if is_priority:
            priority.append(relative)
            manifest_contents[relative] = content
        file_character_counts[relative] = len(content)
        total_characters += file_character_counts[relative]
        chunks.extend(_chunk_file(relative, content, is_priority, config))

    return ScanResult(
        repository_path=root,
        directory_tree=_build_tree(included),
        included_files=included,
        priority_files=priority,
        manifest_contents=manifest_contents,
        file_chunks=chunks,
        file_character_counts=file_character_counts,
        total_characters=total_characters,
    )


def _load_gitignore_specs(root: Path) -> dict[Path, GitIgnoreSpec]:
    """Compile each traversable `.gitignore` with Git's ignore semantics."""
    specs: dict[Path, GitIgnoreSpec] = {}
    for current, directories, filenames in _walk(root):
        directories[:] = sorted(
            name
            for name in directories
            if name not in DEFAULT_IGNORED_DIRECTORIES and not (Path(current) / name).is_symlink()
        )
        if ".gitignore" not in filenames:
            continue
        directory = Path(current)
        gitignore_path = directory / ".gitignore"
        try:
            lines = gitignore_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as error:
            raise OSError(f"Unable to read {gitignore_path}: {error}") from error
        specs[directory] = GitIgnoreSpec.from_lines(lines)
    return specs


def _walk_files(root: Path) -> Iterator[Path]:
    """Yield files without following symlinks or descending into standard build dirs."""
    for current, directories, filenames in _walk(root):
        directories[:] = sorted(
            name
            for name in directories
            if name not in DEFAULT_IGNORED_DIRECTORIES and not (Path(current) / name).is_symlink()
        )
        for filename in sorted(filenames):
            path = Path(current) / filename
            if not path.is_symlink() and path.is_file():
                yield path


def _walk(root: Path) -> Iterator[tuple[str, list[str], list[str]]]:
    """Expose os.walk with an explicit type for in-place directory filtering."""
    import os

    yield from os.walk(root, topdown=True, followlinks=False)


def _is_ignored(
    path: Path,
    relative: str,
    root: Path,
    gitignore_specs: dict[Path, GitIgnoreSpec],
    configured_spec: GitIgnoreSpec,
) -> bool:
    """Apply configured path patterns and repository `.gitignore` rules."""
    parts = Path(relative).parts
    if any(part in DEFAULT_IGNORED_DIRECTORIES for part in parts):
        return True
    if configured_spec.match_file(relative):
        return True
    relative_parts = Path(relative).parts
    parent_directories = [root]
    for part in relative_parts[:-1]:
        parent_directories.append(parent_directories[-1] / part)
    for directory in parent_directories:
        candidate = directory.relative_to(root).as_posix()
        if candidate == ".":
            continue
        if _matches_gitignore_rules(candidate + "/", root, directory.parent, gitignore_specs):
            return True

    return (
        _matches_gitignore_rules(relative, root, path.parent, gitignore_specs)
        or path.name.lower() in LOCKFILES
    )


def _matches_gitignore_rules(
    relative: str,
    root: Path,
    last_scope: Path,
    gitignore_specs: dict[Path, GitIgnoreSpec],
) -> bool:
    """Apply matching ignore rules from the root through a file's parent directory."""
    ignored = False
    scopes = [root]
    for part in last_scope.relative_to(root).parts:
        scopes.append(scopes[-1] / part)
    for scope in scopes:
        spec = gitignore_specs.get(scope)
        if spec is None:
            continue
        scoped_path = Path(relative).relative_to(scope.relative_to(root))
        result = spec.check_file(scoped_path.as_posix())
        if result.include is not None:
            ignored = result.include
    return ignored


def _chunk_file(
    relative_path: str,
    content: str,
    high_priority: bool,
    settings: Settings,
) -> list[FileChunk]:
    """Split text near the character target and retain source line locations."""
    lines = content.splitlines(keepends=True)
    if not lines:
        return [
            FileChunk(
                relative_path=relative_path,
                start_line=1,
                end_line=1,
                content="",
                high_priority=high_priority,
            )
        ]

    line_numbers: list[int] = []
    fragments: list[str] = []
    for line_number, line in enumerate(lines, start=1):
        for offset in range(0, len(line), settings.chunk_size_chars):
            line_numbers.append(line_number)
            fragments.append(line[offset : offset + settings.chunk_size_chars])

    chunks: list[FileChunk] = []
    start = 0
    while start < len(fragments):
        end = start
        char_count = 0
        while end < len(fragments):
            next_size = len(fragments[end])
            if end > start and char_count + next_size > settings.chunk_size_chars:
                break
            char_count += next_size
            end += 1
            if char_count >= settings.chunk_size_chars:
                break

        chunks.append(
            FileChunk(
                relative_path=relative_path,
                start_line=line_numbers[start],
                end_line=line_numbers[end - 1],
                content="".join(fragments[start:end]),
                high_priority=high_priority,
            )
        )
        if end == len(fragments):
            break
        start = max(start + 1, end - settings.chunk_overlap_lines)
    return chunks


def _build_tree(included_files: list[str]) -> str:
    """Render included file paths as an ASCII directory tree."""
    tree: dict[str, dict] = {}
    for file_path in included_files:
        current = tree
        for part in Path(file_path).parts:
            current = current.setdefault(part, {})

    lines: list[str] = ["."]

    def append_children(node: dict[str, dict], prefix: str) -> None:
        names = sorted(node)
        for index, name in enumerate(names):
            is_last = index == len(names) - 1
            lines.append(f"{prefix}{'`-- ' if is_last else '|-- '}{name}")
            append_children(node[name], prefix + ("    " if is_last else "|   "))

    append_children(tree, "")
    return "\n".join(lines)
