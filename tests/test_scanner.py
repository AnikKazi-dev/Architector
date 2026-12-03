"""Unit tests for repository scanning behavior."""

from pathlib import Path

from architector.config import Settings
from architector.scanner import scan_repository


def test_scanner_respects_gitignore_and_excludes_lockfiles(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("ignored/\n*.secret\n", encoding="utf-8")
    (tmp_path / "ignored").mkdir()
    (tmp_path / "ignored" / "hidden.py").write_text("hidden = True\n", encoding="utf-8")
    (tmp_path / "visible.py").write_text("visible = True\n", encoding="utf-8")
    (tmp_path / "notes.secret").write_text("secret\n", encoding="utf-8")
    (tmp_path / "uv.lock").write_text("lock contents\n", encoding="utf-8")

    result = scan_repository(tmp_path)

    assert result.included_files == [".gitignore", "visible.py"]
    assert "ignored/hidden.py" not in result.included_files
    assert "notes.secret" not in result.included_files
    assert "uv.lock" not in result.included_files


def test_scanner_generates_ascii_directory_tree(tmp_path: Path) -> None:
    (tmp_path / "src" / "architector").mkdir(parents=True)
    (tmp_path / "src" / "architector" / "cli.py").write_text("app = True\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Project\n", encoding="utf-8")

    result = scan_repository(tmp_path)

    assert result.directory_tree.splitlines() == [
        ".",
        "|-- README.md",
        "`-- src",
        "    `-- architector",
        "        `-- cli.py",
    ]


def test_scanner_retains_manifest_contents_as_priority_context(tmp_path: Path) -> None:
    content = '[project]\nname = "sample"\n'
    (tmp_path / "pyproject.toml").write_bytes(content.encode("utf-8"))

    result = scan_repository(tmp_path)

    assert result.priority_files == ["pyproject.toml"]
    assert result.manifest_contents == {"pyproject.toml": content}


def test_nested_gitignore_can_override_parent_rule(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("*.tmp\n", encoding="utf-8")
    nested = tmp_path / "src"
    nested.mkdir()
    (nested / ".gitignore").write_text("!keep.tmp\n", encoding="utf-8")
    (nested / "keep.tmp").write_text("included\n", encoding="utf-8")
    (nested / "drop.tmp").write_text("ignored\n", encoding="utf-8")

    result = scan_repository(tmp_path)

    assert "src/keep.tmp" in result.included_files
    assert "src/drop.tmp" not in result.included_files


def test_large_files_are_chunked_with_overlapping_line_ranges(tmp_path: Path) -> None:
    (tmp_path / "large.py").write_bytes(("0123456789\n" * 8).encode("utf-8"))
    settings = Settings(chunk_size_chars=25, chunk_overlap_lines=1)

    result = scan_repository(tmp_path, settings)

    chunks = result.file_chunks
    assert len(chunks) > 1
    assert all(len(chunk.content) <= 33 for chunk in chunks)
    assert chunks[0].end_line == chunks[1].start_line
    assert chunks[0].relative_path == "large.py"
    assert result.total_characters == 88


def test_single_long_line_is_split_to_chunk_target(tmp_path: Path) -> None:
    (tmp_path / "minified.js").write_text("x" * 37, encoding="utf-8")
    settings = Settings(chunk_size_chars=10, chunk_overlap_lines=1)

    result = scan_repository(tmp_path, settings)

    assert len(result.file_chunks) > 1
    assert all(len(chunk.content) <= 10 for chunk in result.file_chunks)
    assert all(chunk.start_line == chunk.end_line == 1 for chunk in result.file_chunks)
