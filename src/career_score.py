"""Career relevance scoring facade."""

from __future__ import annotations

from .candidate_parser import _career_score


def career_score(display_title: str, title: str, career_text: str, titles: set[str]) -> tuple[float, list[str]]:
    return _career_score(display_title, title, career_text, titles)
