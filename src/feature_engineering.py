"""Feature engineering entry points."""

from __future__ import annotations

from typing import Any

from .candidate_parser import extract_candidate_features


def build_features(candidate: dict[str, Any]) -> dict[str, Any]:
    return extract_candidate_features(candidate)

