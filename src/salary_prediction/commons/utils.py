"""Logging and small utilities."""

import hashlib
import logging
import os
import sys
import warnings
from pathlib import Path

from git import InvalidGitRepositoryError, Repo
from loguru import logger

from salary_prediction.commons.constants import DEFAULT_TRACKING_URI, PROJECT_ROOT, TRACKING_URI_ENV


def setup_logging(level: str = "INFO") -> None:
    """Configure loguru with a compact console format.

    Args:
        level (str): Minimum log level.
    """
    logger.remove()
    logger.add(sys.stderr, level=level, format="<green>{time:HH:mm:ss}</green> | <level>{level:<7}</level> | {message}")
    logging.getLogger("mlflow").setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", category=UserWarning, module="mlflow")


def resolve_path(path: str | Path) -> Path:
    """Resolve a catalog path against the project root.

    Args:
        path (str | Path): Absolute path or path relative to the project root.

    Returns:
        Path: Absolute path.
    """
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def file_sha256(path: Path, length: int = 12) -> str:
    """Short SHA-256 of a file, used as dataset version.

    Args:
        path (Path): File to hash.
        length (int): Number of hex characters to keep.

    Returns:
        str: Truncated hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def git_info(root: Path = PROJECT_ROOT) -> dict[str, str]:
    """Current commit and dirty flag of the repository.

    Args:
        root (Path): Any folder inside the repository.

    Returns:
        dict[str, str]: Keys ``git_commit`` and ``git_dirty``.
    """
    try:
        repo = Repo(root, search_parent_directories=True)
        return {"git_commit": repo.head.commit.hexsha, "git_dirty": str(repo.is_dirty(untracked_files=True))}
    except (InvalidGitRepositoryError, ValueError):
        return {"git_commit": "unknown", "git_dirty": "unknown"}


def get_tracking_uri() -> str:
    """MLflow tracking URI from the environment, with the local Docker server as default.

    Returns:
        str: Tracking URI.
    """
    return os.getenv(TRACKING_URI_ENV, DEFAULT_TRACKING_URI)
