"""Loading and CSV writing helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Iterator

from .utils import read_jsonl


CSV_HEADER = ["candidate_id", "rank", "score", "reasoning"]


def iter_candidates(path: Path) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        yield from read_jsonl(path)
        return

    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        yield from data
    else:
        raise ValueError(f"Unsupported candidate JSON structure in {path}")


def write_submission(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "candidate_id": row["candidate_id"],
                    "rank": int(row["rank"]),
                    "score": f"{float(row['score']):.6f}",
                    "reasoning": row["reasoning"],
                }
            )


def load_artifact_features(path: Path) -> Iterator[dict[str, Any]]:
    yield from read_jsonl(path)

