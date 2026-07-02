#!/usr/bin/env python3
"""Produce a Redrob-compliant top-100 submission CSV."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from config import ARTIFACT_DIR, DATA_DIR, DEFAULT_TOP_K, MODEL_DIR, PROJECT_ROOT
from src.loader import write_submission
from src.ranker import rank_from_candidates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank Redrob candidates for the released JD.")
    parser.add_argument("--candidates", type=Path, default=DATA_DIR / "candidates.jsonl")
    parser.add_argument("--jd", type=Path, default=DATA_DIR / "job_description.docx")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "submission.csv")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--model", type=Path, default=MODEL_DIR)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--semantic-backend", choices=["auto", "sentence-transformer", "hashing"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    rows = rank_from_candidates(
        candidate_path=args.candidates,
        jd_path=args.jd,
        artifacts_dir=args.artifacts,
        model_path=args.model,
        top_k=args.top_k,
        semantic_backend=args.semantic_backend,
    )
    write_submission(args.out, rows)
    summary = {
        "output": str(args.out),
        "rows": len(rows),
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "top_candidate": rows[0]["candidate_id"] if rows else None,
        "artifact_features_used": (args.artifacts / "candidate_features.jsonl").exists(),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

