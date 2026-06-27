"""Embedding registry + get_embedding() auto-fallback.

Fallback chain: configured (RAG_EMBEDDING) -> v1 -> NullEmbedding (BM25-only).
Each strategy self-reports availability in __init__ (no exceptions); get_embedding
picks the first available one. So RAG_EMBEDDING=bge_m3 with FlagEmbedding not
installed -> auto-falls back to v1_chroma instead of crashing.

Why a registry: embedding is an interface with coexisting implementations
(v1 / BGE-M3 / API), switched by env + A/B dual-run; v1 is always registered as
the fallback, so when a heavyweight option (BGE-M3) is unavailable it degrades
honestly rather than crashing.
"""
from __future__ import annotations

import logging

from .embeddings import (BGEM3Embedding, NullEmbedding, V1ChromaEmbedding,
                         APIEmbedding)

logger = logging.getLogger("v2.rag.registry")

_FACTORIES = {
    "v1": V1ChromaEmbedding,
    "bge_m3": BGEM3Embedding,
    "api": APIEmbedding,
}
_INSTANCES: dict[str, object] = {}


def _instance(name: str):
    """Singleton (keyed by name). Unknown name -> NullEmbedding."""
    cls = _FACTORIES.get(name)
    if cls is None:
        return NullEmbedding()
    if name not in _INSTANCES:
        _INSTANCES[name] = cls()
    return _INSTANCES[name]


def get_embedding(which: str | None = None):
    """Pick an embedding by RAG_EMBEDDING; auto-fallback on unavailable.

    Fallback chain: configured -> v1 -> null. The returned object always has
    .name/.available/.dim/.embed. Never raises.
    """
    from .. import config
    config.reload()
    requested = (which or config.RAG_EMBEDDING or "v1").strip().lower()
    chain = [requested]
    if requested != "v1":
        chain.append("v1")                  # fallback to v1
    chosen = None
    fell_back = False
    for i, w in enumerate(chain):
        e = _instance(w)
        if e.available:
            chosen = e
            fell_back = i > 0               # used a fallback slot (not first candidate) = real degradation
            break
    if chosen is None:
        chosen = NullEmbedding()            # all unavailable -> BM25-only
        fell_back = True
    if fell_back:
        logger.warning("RAG_EMBEDDING=%s 不可用,降级到 %s", requested, chosen.name)
    return chosen


def list_embeddings() -> list[dict]:
    """Availability of each embedding (for verify_demo / reports)."""
    return [{"name": n, "available": _instance(n).available,
             "dim": _instance(n).dim} for n in _FACTORIES]


def reset_cache() -> None:
    """For tests: clear the singleton cache (force rebuild after env change)."""
    _INSTANCES.clear()
