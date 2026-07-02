#!/usr/bin/env python3
"""Local smoke tests for the Redrob ranker."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DATA_DIR  # noqa: E402
from src.loader import write_submission  # noqa: E402
from src.ranker import rank_from_candidates  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local validation checks.")
    parser.add_argument("--full", action="store_true", help="Run against full candidates.jsonl and validator.")
    return parser.parse_args()


def assert_submission_shape(path: Path, expected_rows: int = 100) -> None:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == expected_rows, f"expected {expected_rows} rows, found {len(rows)}"
    ranks = [int(row["rank"]) for row in rows]
    assert ranks == list(range(1, expected_rows + 1))
    ids = [row["candidate_id"] for row in rows]
    assert len(ids) == len(set(ids))
    scores = [float(row["score"]) for row in rows]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
    reasonings = [row["reasoning"] for row in rows]
    assert all(reasonings)
    assert len(set(reasonings)) == len(reasonings)


def make_sample_jsonl(path: Path) -> None:
    sample = json.loads((DATA_DIR / "sample_candidates.json").read_text(encoding="utf-8"))
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in sample:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def run_sample_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        sample_path = Path(tmp) / "sample.jsonl"
        make_sample_jsonl(sample_path)
        rows = rank_from_candidates(
            candidate_path=sample_path,
            jd_path=DATA_DIR / "job_description.docx",
            artifacts_dir=None,
            top_k=20,
            semantic_backend="hashing",
        )
        assert len(rows) == 20
        assert len({row["candidate_id"] for row in rows}) == 20
        assert all(rows[i]["score"] >= rows[i + 1]["score"] for i in range(len(rows) - 1))
    print("Sample ranking smoke test passed.")


def run_full_test() -> None:
    output = ROOT / "sample_output" / "submission.csv"
    rows = rank_from_candidates(
        candidate_path=DATA_DIR / "candidates.jsonl",
        jd_path=DATA_DIR / "job_description.docx",
        artifacts_dir=ROOT / "artifacts",
        top_k=100,
        semantic_backend="hashing",
    )
    write_submission(output, rows)
    assert_submission_shape(output)
    validator = DATA_DIR / "validate_submission.py"
    result = subprocess.run([sys.executable, str(validator), str(output)], cwd=str(ROOT), text=True, capture_output=True)
    if result.returncode != 0:
        raise AssertionError(result.stdout + result.stderr)
    print(result.stdout.strip())
    print(f"Full validation passed: {output}")


def main() -> None:
    args = parse_args()
    run_sample_test()
    if args.full:
        run_full_test()


if __name__ == "__main__":
    main()

