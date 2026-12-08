"""Where things live: the repository root, model weights, and the optional .env file."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(path: str | Path) -> Path:
    """A path from a config file: `~` expanded, relative paths taken from the repository root."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return REPO_ROOT / p


def model_path(repo_id: str) -> str:
    """The local copy `$TWINTEST_MODELS_DIR/<repo_id>` if it exists, otherwise the Hugging Face hub id."""
    root = os.environ.get("TWINTEST_MODELS_DIR")
    if root and (Path(root).expanduser() / repo_id).exists():
        return str(Path(root).expanduser() / repo_id)
    return repo_id


def load_env(path: Path = REPO_ROOT / ".env") -> None:
    """Export the KEY=VALUE lines of the repository's .env file (e.g. HF_TOKEN); the shell environment wins."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def shown(path: Path) -> str:
    """A path as written in reports: relative to the repository root when inside it, absolute otherwise."""
    path = Path(path)
    if path.is_relative_to(REPO_ROOT):
        return str(path.relative_to(REPO_ROOT))
    return str(path)
