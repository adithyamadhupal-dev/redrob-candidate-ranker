"""Behavioral signal scoring facade."""

from __future__ import annotations

from typing import Any

from .candidate_parser import _behavior_score


def behavior_score(signals: dict[str, Any]) -> float:
    return _behavior_score(signals)

