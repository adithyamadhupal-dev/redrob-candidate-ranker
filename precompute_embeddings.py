#!/usr/bin/env python3
"""Precompute candidate features and offline semantic scores."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from config import ARTIFACT_DIR, DATA_DIR, MODEL_DIR
from src.candidate_parser import extract_candidate_features
from src.embedding import SemanticBackend, cosine
from src.jd_parser import parse_job_description
from src.loader import iter_candidates
from src.utils import clamp, ensure_dir, stable_hash_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute Redrob ranking artifacts.")
    parser.add_argument("--candidates", type=Path, default=DATA_DIR / "candidates.jsonl")
    parser.add_argument("--jd", type=Path, default=DATA_DIR / "job_description.docx")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--model", type=Path, default=MODEL_DIR)
    parser.add_argument("--semantic-backend", choices=["auto", "sentence-transformer", "hashing"], default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--save-embeddings", action="store_true", help="Also write raw .npy embedding arrays.")
    return parser.parse_args()


def flush_batch(
    features_batch: list[dict],
    backend: SemanticBackend,
    jd_vec: list[float],
    feature_file,
    embeddings: list[list[float]] | None,
) -> int:
    if not features_batch:
        return 0
    vectors = backend.encode([row["text"] for row in features_batch], batch_size=len(features_batch))
    for features, vector in zip(features_batch, vectors):
        features["semantic_score"] = clamp((cosine(vector, jd_vec) + 1.0) / 2.0)
        features.pop("text", None)
        feature_file.write(json.dumps(features, ensure_ascii=True, separators=(",", ":")) + "\n")
        if embeddings is not None:
            embeddings.append(vector)
    return len(features_batch)


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    ensure_dir(args.artifacts)
    jd = parse_job_description(args.jd)
    backend = SemanticBackend(model_path=args.model, backend=args.semantic_backend)
    jd_vec = backend.encode_one(jd["text"])

    feature_path = args.artifacts / "candidate_features.jsonl"
    metadata_path = args.artifacts / "metadata.json"
    embedding_path = args.artifacts / "candidate_embeddings.npy"
    jd_embedding_path = args.artifacts / "jd_embedding.npy"
    embeddings: list[list[float]] | None = [] if args.save_embeddings else None
    total = 0

    with feature_path.open("w", encoding="utf-8", newline="\n") as f:
        batch: list[dict] = []
        for candidate in iter_candidates(args.candidates):
            batch.append(extract_candidate_features(candidate))
            if len(batch) >= args.batch_size:
                total += flush_batch(batch, backend, jd_vec, f, embeddings)
                batch = []
        total += flush_batch(batch, backend, jd_vec, f, embeddings)

    saved_numpy = False
    if args.save_embeddings and embeddings is not None:
        try:
            import numpy as np

            np.save(embedding_path, np.asarray(embeddings, dtype="float32"))
            np.save(jd_embedding_path, np.asarray(jd_vec, dtype="float32"))
            saved_numpy = True
        except Exception:
            saved_numpy = False

    metadata = {
        "candidate_count": total,
        "candidates_path": str(args.candidates),
        "candidates_sha256": stable_hash_file(args.candidates),
        "jd_path": str(args.jd),
        "jd_sha256": stable_hash_file(args.jd),
        "semantic_backend": backend.backend,
        "model_path": str(args.model),
        "feature_path": str(feature_path),
        "embeddings_saved": saved_numpy,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
