"""Candidate ranking orchestration."""

from __future__ import annotations

import heapq
from pathlib import Path
from typing import Any, Iterable

from config import DEFAULT_TOP_K, MODEL_DIR

from .candidate_parser import extract_candidate_features
from .embedding import SemanticBackend, cosine
from .jd_parser import parse_job_description
from .loader import iter_candidates, load_artifact_features
from .reasoning import generate_reasoning
from .scoring import score_candidate
from .utils import clamp


def rank_from_candidates(
    candidate_path: Path,
    jd_path: Path,
    artifacts_dir: Path | None = None,
    model_path: Path = MODEL_DIR,
    top_k: int = DEFAULT_TOP_K,
    semantic_backend: str = "auto",
) -> list[dict[str, Any]]:
    jd = parse_job_description(jd_path)
    artifact_features = artifacts_dir / "candidate_features.jsonl" if artifacts_dir else None
    if artifact_features and artifact_features.exists():
        feature_rows = load_artifact_features(artifact_features)
    else:
        backend = SemanticBackend(model_path=model_path, backend=semantic_backend)
        jd_vec = backend.encode_one(jd["text"])

        def generated_rows() -> Iterable[dict[str, Any]]:
            for candidate in iter_candidates(candidate_path):
                features = extract_candidate_features(candidate)
                cand_vec = backend.encode_one(features["text"])
                features["semantic_score"] = clamp((cosine(cand_vec, jd_vec) + 1.0) / 2.0)
                yield features

        feature_rows = generated_rows()

    heap: list[tuple[float, str, dict[str, Any], dict[str, Any]]] = []
    for features in feature_rows:
        scored = score_candidate(features)
        heapq.heappush(heap, (scored["score"], features["candidate_id"], scored, features))
        if len(heap) > top_k:
            heapq.heappop(heap)

    ranked_pairs = sorted(heap, key=lambda row: (-round(float(row[2]["score"]), 6), row[1]))
    rows: list[dict[str, Any]] = []
    for rank, (_, _, scored, features) in enumerate(ranked_pairs, start=1):
        score = round(float(scored["score"]), 6)
        rows.append(
            {
                "candidate_id": scored["candidate_id"],
                "rank": rank,
                "score": score,
                "reasoning": generate_reasoning(features, rank),
            }
        )
    return rows
