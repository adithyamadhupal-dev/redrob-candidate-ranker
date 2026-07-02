"""Small CLI helpers used by scripts."""

from __future__ import annotations

from pathlib import Path


def project_relative(path: Path) -> str:
    try:
        return str(path.resolve())
    except OSError:
        return str(path)

