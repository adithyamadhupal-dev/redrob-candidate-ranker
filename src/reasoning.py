"""Deterministic, fact-grounded reasoning generation."""

from __future__ import annotations

from typing import Any

from .utils import normalize_text, safe_float


def generate_reasoning(features: dict[str, Any], rank: int) -> str:
    profile = features.get("profile", {})
    signals = features.get("signals", {})
    skills = features.get("skills", {})
    components = features.get("components", {})
    concerns = features.get("concerns", [])

    title = normalize_text(profile.get("title")) or "Candidate"
    years = safe_float(profile.get("years_of_experience"))
    company = normalize_text(profile.get("current_company"))
    location = normalize_text(profile.get("location"))

    matched_skills = [row["name"] for row in skills.get("matched", [])[:4]]
    if matched_skills:
        skill_phrase = "matching skills include " + ", ".join(matched_skills)
    else:
        skill_phrase = "limited explicit retrieval or ML skill evidence"

    evidence = features.get("career_evidence", [])
    if evidence:
        career_phrase = evidence[0]
    elif company:
        career_phrase = f"current company is {company}"
    else:
        career_phrase = "career history is available"

    behavior_bits: list[str] = []
    if signals.get("open_to_work_flag"):
        behavior_bits.append("open to work")
    response_rate = signals.get("recruiter_response_rate")
    if isinstance(response_rate, (int, float)):
        behavior_bits.append(f"{response_rate:.0%} recruiter response rate")
    notice = signals.get("notice_period_days")
    if isinstance(notice, int):
        behavior_bits.append(f"{notice}-day notice")
    if location:
        behavior_bits.append(location)
    behavior_phrase = "; ".join(behavior_bits[:3]) if behavior_bits else "behavioral signals are mixed"

    if concerns:
        concern = f" Concern: {concerns[0]}."
    elif components.get("behavior", 0.0) < 0.45:
        concern = " Concern: availability signals are weaker than the profile match."
    elif rank > 75:
        concern = " Concern: included near the cutoff due to weaker overall fit."
    else:
        concern = ""

    first = (
        f"{title} with {years:.1f} years; {skill_phrase}, and {career_phrase} for the Senior AI Engineer JD."
    )
    second = f"Signals: {behavior_phrase}.{concern}"
    return f"{first} {second}"[:700]

