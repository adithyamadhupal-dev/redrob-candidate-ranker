"""Candidate feature extraction from the Redrob JSON schema."""

from __future__ import annotations

from typing import Any

from config import (
    ADJACENT_TITLES,
    CORE_AI_SKILLS,
    CV_SPEECH_ROBOTICS_TERMS,
    NEGATIVE_TITLES,
    POSITIVE_CAREER_TERMS,
    PRODUCT_INDUSTRIES,
    PRODUCTION_TERMS,
    REFERENCE_DATE,
    SERVICE_INDUSTRIES,
    STRONG_TITLES,
    SUPPORTING_SKILLS,
)

from .utils import clamp, contains_any, count_terms, days_since, normalize_key, normalize_text, safe_float, safe_int


PROFICIENCY_WEIGHT = {
    "beginner": 0.25,
    "intermediate": 0.55,
    "advanced": 0.82,
    "expert": 1.0,
}


def candidate_text(candidate: dict[str, Any]) -> str:
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    parts = [
        profile.get("headline", ""),
        profile.get("summary", ""),
        profile.get("current_title", ""),
        profile.get("current_industry", ""),
    ]
    for job in career:
        parts.extend([job.get("title", ""), job.get("industry", ""), job.get("description", "")])
    parts.extend(skill.get("name", "") for skill in skills)
    return normalize_text(" ".join(parts))


def extract_candidate_features(candidate: dict[str, Any]) -> dict[str, Any]:
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    career = candidate.get("career_history", []) or []
    skills = candidate.get("skills", []) or []
    education = candidate.get("education", []) or []
    text = candidate_text(candidate)
    title = normalize_key(profile.get("current_title"))
    career_text = normalize_text(
        " ".join(
            f"{job.get('title', '')} {job.get('industry', '')} {job.get('description', '')}"
            for job in career
        )
    )
    all_industries = {normalize_key(job.get("industry")) for job in career}
    all_titles = {normalize_key(job.get("title")) for job in career}

    skill_features = _skill_features(skills, signals.get("skill_assessment_scores", {}))
    career_score, career_evidence = _career_score(profile.get("current_title", ""), title, career_text, all_titles)
    penalties, concerns = _penalties(profile, career, skills, text, skill_features, career_score)

    return {
        "candidate_id": candidate.get("candidate_id", ""),
        "text": text,
        "profile": {
            "title": normalize_text(profile.get("current_title")),
            "headline": normalize_text(profile.get("headline")),
            "summary": normalize_text(profile.get("summary")),
            "location": normalize_text(profile.get("location")),
            "country": normalize_text(profile.get("country")),
            "years_of_experience": safe_float(profile.get("years_of_experience")),
            "current_company": normalize_text(profile.get("current_company")),
            "current_industry": normalize_text(profile.get("current_industry")),
        },
        "signals": _signal_snapshot(signals),
        "education": {
            "best_tier": _best_education_tier(education),
            "fields": [normalize_text(row.get("field_of_study")) for row in education],
        },
        "skills": skill_features,
        "components": {
            "career": career_score,
            "skills": skill_features["score"],
            "experience": _experience_score(safe_float(profile.get("years_of_experience"))),
            "product_company": _product_company_score(all_industries, title),
            "location": _location_score(profile, signals),
            "behavior": _behavior_score(signals),
            "tie_signal": _tie_signal(signals, education),
        },
        "penalties": penalties,
        "concerns": concerns,
        "career_evidence": career_evidence,
    }


def _skill_features(skills: list[dict[str, Any]], assessments: dict[str, Any]) -> dict[str, Any]:
    matched: list[dict[str, Any]] = []
    weighted_total = 0.0
    possible = 7.5
    zero_expert = []

    for skill in skills:
        name = normalize_text(skill.get("name"))
        key = normalize_key(name)
        if not key:
            continue
        proficiency = normalize_key(skill.get("proficiency"))
        duration = safe_int(skill.get("duration_months"))
        endorsements = safe_int(skill.get("endorsements"))
        if proficiency == "expert" and duration == 0:
            zero_expert.append(name)

        base = 0.0
        if key in CORE_AI_SKILLS:
            base = 1.0
        elif key in SUPPORTING_SKILLS:
            base = 0.45
        elif any(term in key for term in CORE_AI_SKILLS):
            base = 0.65

        if base <= 0:
            continue

        prof_weight = PROFICIENCY_WEIGHT.get(proficiency, 0.4)
        duration_weight = clamp(duration / 48.0, 0.15, 1.0)
        endorsement_weight = clamp(endorsements / 40.0, 0.2, 1.0)
        assessment = safe_float(assessments.get(name), default=-1.0)
        assessment_weight = 1.0 if assessment < 0 else clamp(assessment / 80.0, 0.4, 1.15)
        contribution = base * (0.45 * prof_weight + 0.35 * duration_weight + 0.20 * endorsement_weight) * assessment_weight
        weighted_total += contribution
        matched.append(
            {
                "name": name,
                "proficiency": proficiency,
                "duration_months": duration,
                "endorsements": endorsements,
                "contribution": round(contribution, 4),
            }
        )

    matched.sort(key=lambda row: (-row["contribution"], row["name"]))
    return {
        "score": clamp(weighted_total / possible),
        "matched": matched[:12],
        "matched_count": len(matched),
        "zero_expert": zero_expert,
    }


def _career_score(display_title: str, title: str, career_text: str, all_titles: set[str]) -> tuple[float, list[str]]:
    score = 0.0
    evidence: list[str] = []
    if title in STRONG_TITLES:
        score += 0.45
        evidence.append(f"current title is {normalize_text(display_title)}")
    elif title in ADJACENT_TITLES:
        score += 0.24
        evidence.append(f"adjacent engineering title is {normalize_text(display_title)}")
    elif title in NEGATIVE_TITLES:
        score -= 0.20

    strong_history = sorted(all_titles & STRONG_TITLES)
    if strong_history:
        score += 0.18
        evidence.append(f"career history includes {strong_history[0]}")

    positive_hits = count_terms(career_text, POSITIVE_CAREER_TERMS)
    production_hits = count_terms(career_text, PRODUCTION_TERMS)
    score += clamp(positive_hits / 8.0) * 0.28
    score += clamp(production_hits / 8.0) * 0.18
    if positive_hits:
        evidence.append("career descriptions mention retrieval, ranking, ML, or search")
    if production_hits:
        evidence.append("career descriptions include production/shipping language")

    return clamp(score), evidence[:3]


def _experience_score(years: float) -> float:
    if 5.0 <= years <= 9.0:
        return 1.0
    if 4.0 <= years < 5.0:
        return 0.78
    if 9.0 < years <= 11.0:
        return 0.82
    if 3.0 <= years < 4.0:
        return 0.48
    if 11.0 < years <= 14.0:
        return 0.55
    return 0.25


def _product_company_score(industries: set[str], title: str) -> float:
    product_hits = len(industries & PRODUCT_INDUSTRIES)
    service_hits = len(industries & SERVICE_INDUSTRIES)
    score = 0.35
    if product_hits:
        score += 0.45
    if title in STRONG_TITLES:
        score += 0.15
    if service_hits and not product_hits:
        score -= 0.20
    return clamp(score)


def _location_score(profile: dict[str, Any], signals: dict[str, Any]) -> float:
    from config import PREFERRED_LOCATION_TERMS

    location = normalize_key(profile.get("location"))
    country = normalize_key(profile.get("country"))
    willing = bool(signals.get("willing_to_relocate"))
    for term, score in PREFERRED_LOCATION_TERMS.items():
        if term in location:
            return score
    if country == "india":
        return 0.68 if willing else 0.48
    return 0.42 if willing else 0.20


def _behavior_score(signals: dict[str, Any]) -> float:
    last_active_days = days_since(signals.get("last_active_date"), REFERENCE_DATE)
    if last_active_days is None:
        recency = 0.25
    elif last_active_days <= 30:
        recency = 1.0
    elif last_active_days <= 90:
        recency = 0.75
    elif last_active_days <= 180:
        recency = 0.42
    else:
        recency = 0.12

    response = clamp(safe_float(signals.get("recruiter_response_rate")))
    response_time = safe_float(signals.get("avg_response_time_hours"), 999.0)
    response_speed = 1.0 - clamp(response_time / 240.0)
    github = safe_float(signals.get("github_activity_score"), -1.0)
    github_score = 0.35 if github < 0 else clamp(github / 80.0)
    notice = safe_int(signals.get("notice_period_days"))
    notice_score = 1.0 if notice <= 30 else 0.72 if notice <= 60 else 0.45 if notice <= 90 else 0.18
    interview = clamp(safe_float(signals.get("interview_completion_rate"), 0.5))
    completeness = clamp(safe_float(signals.get("profile_completeness_score")) / 100.0)
    open_to_work = 1.0 if signals.get("open_to_work_flag") else 0.25
    saved = clamp(safe_int(signals.get("saved_by_recruiters_30d")) / 8.0)
    search = clamp(safe_int(signals.get("search_appearance_30d")) / 250.0)

    return clamp(
        0.18 * open_to_work
        + 0.16 * recency
        + 0.18 * response
        + 0.08 * response_speed
        + 0.10 * github_score
        + 0.12 * notice_score
        + 0.10 * interview
        + 0.04 * completeness
        + 0.02 * saved
        + 0.02 * search
    )


def _tie_signal(signals: dict[str, Any], education: list[dict[str, Any]]) -> float:
    completeness = clamp(safe_float(signals.get("profile_completeness_score")) / 100.0)
    github = safe_float(signals.get("github_activity_score"), -1.0)
    github_score = 0.0 if github < 0 else clamp(github / 100.0)
    tier = _best_education_tier(education)
    tier_score = {"tier_1": 1.0, "tier_2": 0.75, "tier_3": 0.45, "tier_4": 0.25}.get(tier, 0.35)
    verified = 0.5 * bool(signals.get("verified_email")) + 0.5 * bool(signals.get("verified_phone"))
    return clamp(0.35 * completeness + 0.30 * github_score + 0.20 * tier_score + 0.15 * verified)


def _best_education_tier(education: list[dict[str, Any]]) -> str:
    order = {"tier_1": 1, "tier_2": 2, "tier_3": 3, "tier_4": 4, "unknown": 5}
    best = "unknown"
    for row in education:
        tier = normalize_key(row.get("tier")) or "unknown"
        if order.get(tier, 5) < order.get(best, 5):
            best = tier
    return best


def _signal_snapshot(signals: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "profile_completeness_score",
        "last_active_date",
        "open_to_work_flag",
        "recruiter_response_rate",
        "avg_response_time_hours",
        "notice_period_days",
        "preferred_work_mode",
        "willing_to_relocate",
        "github_activity_score",
        "saved_by_recruiters_30d",
        "interview_completion_rate",
        "verified_email",
        "verified_phone",
    ]
    return {key: signals.get(key) for key in keys}


def _penalties(
    profile: dict[str, Any],
    career: list[dict[str, Any]],
    skills: list[dict[str, Any]],
    text: str,
    skill_features: dict[str, Any],
    career_score: float,
) -> tuple[dict[str, float], list[str]]:
    penalties: dict[str, float] = {}
    concerns: list[str] = []
    title = normalize_key(profile.get("current_title"))
    industries = {normalize_key(job.get("industry")) for job in career}
    years = safe_float(profile.get("years_of_experience"))
    core_skill_count = sum(1 for row in skill_features["matched"] if normalize_key(row["name"]) in CORE_AI_SKILLS)

    if skill_features["zero_expert"]:
        penalties["honeypot_zero_duration_expert"] = 0.35
        concerns.append("expert skills with zero duration")

    if title in NEGATIVE_TITLES and core_skill_count >= 5 and career_score < 0.35:
        penalties["keyword_stuffing_non_technical_title"] = 0.45
        concerns.append("AI keywords are not backed by a technical career")

    if industries and industries <= SERVICE_INDUSTRIES and career_score < 0.70:
        penalties["service_only_career"] = 0.82
        concerns.append("career appears service-company heavy")

    if "research" in text.lower() and not contains_any(text, PRODUCTION_TERMS) and title in {"ai research engineer", "senior applied scientist"}:
        penalties["pure_research_without_production"] = 0.70
        concerns.append("production deployment evidence is limited")

    cv_hits = count_terms(text, CV_SPEECH_ROBOTICS_TERMS)
    retrieval_hits = count_terms(text, POSITIVE_CAREER_TERMS)
    if cv_hits >= 4 and retrieval_hits <= 1:
        penalties["cv_speech_robotics_only"] = 0.68
        concerns.append("profile leans toward CV/speech/robotics rather than retrieval or NLP")

    if years < 3.5:
        penalties["too_junior"] = min(penalties.get("too_junior", 1.0), 0.72)
        concerns.append("below the preferred seniority range")
    elif years > 13.0 and title not in STRONG_TITLES:
        penalties["seniority_mismatch"] = 0.82
        concerns.append("seniority is above the target band without a strong AI title")

    return penalties, concerns[:3]
