"""Tests for local repository resolution and temporary GitHub clones."""

import subprocess
from pathlib import Path

import pytest

from architector.repository import repository_directory


def test_local_repository_path_does_not_run_git(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_git_call(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("local paths should not invoke git")

    monkeypatch.setattr("architector.repository.subprocess.run", unexpected_git_call)

    with repository_directory(str(tmp_path)) as repository:
        assert repository == tmp_path.resolve()


@pytest.mark.parametrize(
    ("reference", "expected_url"),
    [
        ("https://github.com/example/project", "https://github.com/example/project.git"),
        ("https://github.com/example/project.git", "https://github.com/example/project.git"),
        ("git@github.com:example/project.git", "git@github.com:example/project.git"),
    ],
)
def test_github_clone_is_shallow_and_removed_after_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reference: str,
    expected_url: str,
) -> None:
    calls: list[list[str]] = []

    def fake_run(
        command: list[str],
        *,
        check: bool,
        capture_output: bool,
        text: bool,
        timeout: int,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        clone_path = Path(command[-1])
        clone_path.mkdir()
        (clone_path / "main.py").write_text("app = True\n", encoding="utf-8")
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="",
            stderr="",
        )

    monkeypatch.setattr("architector.repository.subprocess.run", fake_run)

    with repository_directory(reference) as repository:
        assert repository.is_dir()
        assert (repository / "main.py").is_file()
        assert repository.parent.name.startswith("architector-")
        temporary_root = repository.parent

    assert not temporary_root.exists()
    assert len(calls) == 1
    assert calls[0][1:8] == [
        "clone",
        "--depth",
        "1",
        "--single-branch",
        "--no-tags",
        "--no-recurse-submodules",
        expected_url,
    ]


@pytest.mark.parametrize(
    "reference",
    [
        "http://github.com/example/project",
        "https://github.com.example.com/example/project",
        "https://github.com/example/project/tree/main",
        "https://user:password@github.com/example/project",
        "git@notgithub.com:example/project.git",
    ],
)
def test_rejects_unsupported_or_non_repository_urls(reference: str) -> None:
    with pytest.raises(ValueError):
        with repository_directory(reference):
            raise AssertionError("invalid URLs must be rejected before yielding")


def test_clone_error_is_reported_and_temporary_directory_is_cleaned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temporary_roots: list[Path] = []

    def failed_clone(
        command: list[str],
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        temporary_roots.append(Path(command[-1]).parent)
        raise subprocess.CalledProcessError(
            128,
            command,
            stderr="repository not found",
        )

    monkeypatch.setattr("architector.repository.subprocess.run", failed_clone)

    with pytest.raises(ValueError, match="repository not found"):
        with repository_directory("https://github.com/example/missing"):
            raise AssertionError("failed clone must not yield")

    assert len(temporary_roots) == 1
    assert not temporary_roots[0].exists()
