"""Resolve local directories and temporary GitHub repository clones."""

import re
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

SSH_GITHUB_URL_PATTERN = re.compile(r"git@github\.com:([^/]+)/([^/]+?)(?:\.git)?$")
GITHUB_HOST = "github.com"
GIT_CLONE_TIMEOUT_SECONDS = 600
REPOSITORY_PART_PATTERN = re.compile(r"[A-Za-z0-9_.-]+$")
WINDOWS_DRIVE_PATH_PATTERN = re.compile(r"^[A-Za-z]:[\\/]")


@contextmanager
def repository_directory(reference: str) -> Iterator[Path]:
    """Yield a local repository path, cloning GitHub URLs into a temporary directory."""
    remote_url = _github_remote_url(reference)
    if remote_url is None:
        local_path = Path(reference).expanduser()
        if not local_path.exists() or not local_path.is_dir():
            raise ValueError(f"Repository path is not a directory or GitHub URL: {reference}")
        yield local_path.resolve()
        return

    with tempfile.TemporaryDirectory(prefix="architector-") as temporary_directory:
        clone_path = Path(temporary_directory) / "repository"
        command = [
            "git",
            "clone",
            "--depth",
            "1",
            "--single-branch",
            "--no-tags",
            "--no-recurse-submodules",
            remote_url,
            str(clone_path),
        ]
        try:
            subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=GIT_CLONE_TIMEOUT_SECONDS,
            )
        except FileNotFoundError as error:
            raise ValueError(
                "Git is required to analyze a GitHub URL; install Git and retry."
            ) from error
        except subprocess.TimeoutExpired as error:
            raise ValueError(
                f"Cloning repository timed out after {GIT_CLONE_TIMEOUT_SECONDS} seconds."
            ) from error
        except subprocess.CalledProcessError as error:
            detail = error.stderr.strip() if error.stderr else "Git clone failed."
            raise ValueError(f"Unable to clone GitHub repository: {detail}") from error

        yield clone_path


def _github_remote_url(reference: str) -> str | None:
    """Validate supported GitHub HTTPS and SSH repository URLs."""
    if WINDOWS_DRIVE_PATH_PATTERN.match(reference):
        return None
    if reference.startswith("git@"):
        match = SSH_GITHUB_URL_PATTERN.fullmatch(reference)
        if match is None or not _valid_repository_parts(match.group(1), match.group(2)):
            raise ValueError("Use a GitHub SSH URL like git@github.com:owner/repository.git.")
        return reference

    parsed = urlsplit(reference)
    if not parsed.scheme:
        return None
    if (
        parsed.scheme != "https"
        or parsed.hostname is None
        or parsed.hostname.casefold() != GITHUB_HOST
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Use an HTTPS GitHub repository URL, such as https://github.com/owner/repo.")

    parts = parsed.path.strip("/").split("/")
    if len(parts) != 2:
        raise ValueError("Provide the repository URL in the form https://github.com/owner/repo.")
    owner, repository = parts
    repository = repository.removesuffix(".git")
    if not _valid_repository_parts(owner, repository):
        raise ValueError("Provide the repository URL in the form https://github.com/owner/repo.")
    return f"https://{GITHUB_HOST}/{owner}/{repository}.git"


def _valid_repository_parts(owner: str, repository: str) -> bool:
    """Reject URL path traversal and empty owner/repository components."""
    return bool(
        REPOSITORY_PART_PATTERN.fullmatch(owner)
        and REPOSITORY_PART_PATTERN.fullmatch(repository)
        and owner not in {".", ".."}
        and repository not in {".", ".."}
    )
