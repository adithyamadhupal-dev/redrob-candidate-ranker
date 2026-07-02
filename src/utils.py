"""Shared utilities for IO, text normalization, dates, and math."""

from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Iterator
from xml.etree import ElementTree


TOKEN_RE = re.compile(r"[a-z0-9+#.]+")


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def normalize_key(text: Any) -> str:
    return normalize_text(text).lower()


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize_key(text))


@lru_cache(maxsize=512)
def _term_pattern(term: str) -> re.Pattern[str]:
    normalized = re.escape(normalize_key(term))
    normalized = normalized.replace(r"\ ", r"\s+")
    return re.compile(rf"(?<![a-z0-9]){normalized}(?![a-z0-9])")


def contains_any(text: str, terms: Iterable[str]) -> bool:
    low = normalize_key(text)
    return any(_term_pattern(term).search(low) for term in terms)


def count_terms(text: str, terms: Iterable[str]) -> int:
    low = normalize_key(text)
    return sum(1 for term in terms if _term_pattern(term).search(low))


def parse_date(value: Any) -> date | None:
    if not value:
        return None
    try:
        return datetime.strptime(str(value), "%Y-%m-%d").date()
    except ValueError:
        return None


def days_since(value: Any, reference: date) -> int | None:
    parsed = parse_date(value)
    if parsed is None:
        return None
    return max(0, (reference - parsed).days)


def stable_hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")


def read_docx_text(path: Path) -> str:
    """Extract readable paragraph text from a .docx without external packages."""
    with zipfile.ZipFile(path) as zf:
        xml = zf.read("word/document.xml")
    root = ElementTree.fromstring(xml)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    lines: list[str] = []
    for para in root.findall(".//w:p", ns):
        parts = [node.text or "" for node in para.findall(".//w:t", ns)]
        line = normalize_text("".join(parts))
        if line:
            lines.append(line)
    return "\n".join(lines)


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0:
        return vec
    return [v / norm for v in vec]
