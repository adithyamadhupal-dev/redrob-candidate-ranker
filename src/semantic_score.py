"""Semantic scoring helpers."""

from __future__ import annotations

from .embedding import SemanticBackend, cosine


def semantic_score(candidate_text: str, jd_text: str, backend: SemanticBackend) -> float:
    jd_vec = backend.encode_one(jd_text)
    cand_vec = backend.encode_one(candidate_text)
    return max(0.0, min(1.0, (cosine(cand_vec, jd_vec) + 1.0) / 2.0))

