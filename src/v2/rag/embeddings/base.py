"""EmbeddingProvider protocol + NullEmbedding (BM25-only fallback).

The protocol is intentionally minimal: name + available + dim + embed(texts)->vectors.
available is the key to graceful degradation: each strategy self-reports whether it is
usable; the registry does not catch init exceptions (each strategy sets available=False
in __init__ via try/except), guaranteeing get_embedding() never throws.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Embedding strategy interface."""

    name: str
    available: bool           # Whether init succeeded (registry degrades based on this)
    dim: int                  # Vector dimension (0 = unknown/unavailable)

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class NullEmbedding:
    """No embedding (BM25-only fallback): available=False, embed returns empty.

    When V1ChromaEmbedding also fails to initialize (rare: ONNX model missing), the
    registry falls back here; retrieve_v2 sees available=False -> BM25-only (the
    existing v1 degradation path).
    """

    name = "null"
    available = False
    dim = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        return []
