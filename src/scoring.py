"""Final weighted scoring formula."""

from __future__ import annotations

from typing import Any

from config import WEIGHTS

from .utils import clamp


def score_candidate(features: dict[str, Any]) -> dict[str, Any]:
    components = dict(features.get("components", {}))
    semantic = float(features.get("semantic_score", components.get("semantic", 0.0)))
    components["semantic"] = semantic

    weighted = 0.0
    for name, weight in WEIGHTS.items():
        weighted += weight * clamp(float(components.get(name, 0.0)))

    penalty_multiplier = 1.0
    for multiplier in features.get("penalties", {}).values():
        penalty_multiplier *= clamp(float(multiplier), 0.0, 1.0)

    final_score = clamp(weighted * penalty_multiplier)
    return {
        "candidate_id": features["candidate_id"],
        "score": final_score,
        "base_score": weighted,
        "penalty_multiplier": penalty_multiplier,
        "components": components,
    }

