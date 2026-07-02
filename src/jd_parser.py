"""Job description parsing and fixed JD signal extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .utils import normalize_text, read_docx_text


def load_job_description(path: Path) -> str:
    if path.suffix.lower() == ".docx":
        return read_docx_text(path)
    return normalize_text(path.read_text(encoding="utf-8"))


def parse_job_description(path: Path) -> dict[str, Any]:
    text = load_job_description(path)
    return {
        "text": text,
        "role": "Senior AI Engineer",
        "must_have": [
            "embeddings-based retrieval",
            "vector databases",
            "hybrid search",
            "Python",
            "ranking evaluation",
            "production ML systems",
        ],
        "preferred_locations": ["Pune", "Noida", "Delhi NCR", "Hyderabad", "Mumbai"],
        "experience_min": 5.0,
        "experience_max": 9.0,
    }

