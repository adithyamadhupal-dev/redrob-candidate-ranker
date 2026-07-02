"""Offline semantic embedding backends."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable

from config import HASH_EMBEDDING_DIM

from .utils import l2_normalize, tokenize


class SemanticBackend:
    """Small wrapper around either a local SentenceTransformer or hashing vectors."""

    def __init__(self, model_path: Path | None = None, backend: str = "auto", dim: int = HASH_EMBEDDING_DIM):
        self.backend = backend
        self.dim = dim
        self.model = None
        self.model_path = model_path

        if backend not in {"auto", "sentence-transformer", "hashing"}:
            raise ValueError("backend must be auto, sentence-transformer, or hashing")

        if backend in {"auto", "sentence-transformer"} and model_path and model_path.exists():
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(str(model_path), device="cpu")
                self.backend = "sentence-transformer"
            except Exception as exc:
                if backend == "sentence-transformer":
                    raise RuntimeError(f"Could not load local sentence-transformer model at {model_path}: {exc}") from exc
                self.backend = "hashing"
        elif backend == "sentence-transformer":
            raise FileNotFoundError(
                f"Local model directory not found: {model_path}. "
                "Place all-MiniLM-L6-v2 there or use --semantic-backend hashing."
            )
        else:
            self.backend = "hashing"

    def encode(self, texts: Iterable[str], batch_size: int = 128) -> list[list[float]]:
        text_list = list(texts)
        if self.model is not None:
            vectors = self.model.encode(
                text_list,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            return [list(map(float, row)) for row in vectors]
        return [hashing_embedding(text, self.dim) for text in text_list]

    def encode_one(self, text: str) -> list[float]:
        return self.encode([text], batch_size=1)[0]


def hashing_embedding(text: str, dim: int = HASH_EMBEDDING_DIM) -> list[float]:
    vec = [0.0] * dim
    tokens = tokenize(text)
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        idx = value % dim
        sign = 1.0 if (value >> 8) & 1 else -1.0
        vec[idx] += sign
    return l2_normalize(vec)


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))

