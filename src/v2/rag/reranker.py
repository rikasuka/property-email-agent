"""A11 rerank strategy interface: v1 (English cross-encoder, opt-in) / bge (multilingual, A11) / passthrough.

Targets the v1 pain point: reranking uses an English cross-encoder (ms-marco-MiniLM) and is opt-in,
so it is effectively inert in multilingual scenarios. A11 reserves a strategy interface and a real
code path for an always-on multilingual reranker (BGE cross-encoder); if BGE is unavailable it falls
back to passthrough (returns original order) without crashing. Default behavior: when the reranker is
unavailable, passthrough, so retrieve_v2 output is unchanged.

Interface: rerank(query, candidates) -> candidates reordered (original order or reranked).
- PassthroughReranker: always original order (placeholder / fallback / control).
- V1Reranker: wraps v1 _rerank (English cross-encoder; requires ENABLE_RERANK=1 + sentence_transformers).
- BGEReranker: BGE multilingual cross-encoder; model unavailable -> available=False -> passthrough.

Driver note: BGE (bge-reranker-v2-m3) is driven via sentence-transformers CrossEncoder, NOT
FlagEmbedding. FlagEmbedding 1.4.0's compute_score() calls tokenizer.prepare_for_model(), which
transformers 5.x removed (AttributeError); the only fix would be downgrading transformers to 4.x,
which deadlocks against litellm's tokenizers>=0.21 constraint. CrossEncoder drives the SAME model
weights via sentence-transformers (already pinned in requirements.txt), whose predict() API is
compatible with transformers 5.x. Same model, same multilingual accuracy, zero new dependency.

Honesty boundary: with the BGE model not installed locally, the default is passthrough and retrieve_v2
is equivalent to no rerank. The real rerank delta is only measured via A10 nDCG A/B when the model is
installed and RAG_RERANKER=bge; we do not claim "multilingual reranking is done".
"""
from __future__ import annotations

import logging
from typing import Protocol

logger = logging.getLogger("v2.rag.reranker")

# Module-level singleton for the BGE model: loaded once per process, shared across every
# BGEReranker instance (get_reranker builds a fresh instance per retrieve_v2 call). Using
# 1-element lists as mutable holders so the closure-free methods can rebind them. _BGE_TRIED
# remembers a load attempt (success or failure) so we never retry a failed load in-process.
_BGE_MODEL: list = [None]
_BGE_TRIED: list[bool] = [False]


class RerankerStrategy(Protocol):
    name: str

    @property
    def available(self) -> bool: ...

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]: ...


class PassthroughReranker:
    """Returns original order. Fallback / control."""

    name = "passthrough"

    @property
    def available(self) -> bool:
        return False

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        return candidates


class V1Reranker:
    """v1 English cross-encoder (opt-in). Reuses v1 _rerank, does not rewrite the logic."""

    name = "v1"

    @property
    def available(self) -> bool:
        import os
        from ... import rag as v1rag
        return os.getenv("ENABLE_RERANK", "0") == "1" and v1rag._rerank_enabled()

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        if not self.available:
            return candidates
        from ... import rag as v1rag
        return v1rag._rerank(query, list(candidates))


class BGEReranker:
    """BGE cross-encoder (multilingual). Model unavailable -> available=False -> passthrough.

    Driven via sentence-transformers CrossEncoder (see module docstring for the driver rationale).
    The loaded model is cached at MODULE level (_BGE_MODEL / _BGE_TRIED), NOT per instance, because
    get_reranker() builds a fresh BGEReranker on each retrieve_v2 call — an instance-level cache
    would reload the ~2.2GB model on every query (12 queries = 12 loads = timeout). The module-level
    singleton loads exactly once per process; _BGE_TRIED remembers a failed load so we don't retry.
    """

    name = "bge"
    _MODEL_NAME = "BAAI/bge-reranker-v2-m3"

    def _ensure(self):
        if _BGE_TRIED[0]:
            return _BGE_MODEL[0]
        _BGE_TRIED[0] = True
        try:
            from sentence_transformers import CrossEncoder  # type: ignore
            # max_length=512 matches bge-reranker-v2-m3's config; lazy load (first retrieve blocks
            # a few seconds for the ~2.2GB model, then cached as a module singleton for the process lifetime).
            _BGE_MODEL[0] = CrossEncoder(self._MODEL_NAME, max_length=512)
        except Exception as e:                      # noqa: BLE001
            logger.info("BGE reranker unavailable (%s), passthrough", type(e).__name__)
            _BGE_MODEL[0] = None
        return _BGE_MODEL[0]

    @property
    def available(self) -> bool:
        return self._ensure() is not None

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        model = self._ensure()
        if model is None or not candidates:
            return candidates
        try:
            pairs = [[query, c.get("content", "")] for c in candidates]
            scores = model.predict(pairs)
            # CrossEncoder.predict returns np.ndarray; coerce to a plain list of floats so the
            # scores are JSON-serializable for retrieve_v2's downstream consumers.
            scores = [float(s) for s in scores.tolist()]
            for c, s in zip(candidates, scores):
                c["rerank_score"] = s
            return sorted(candidates, key=lambda x: x.get("rerank_score", 0), reverse=True)
        except Exception:                           # noqa: BLE001  rerank failure -> original order, does not affect the main flow
            return candidates


_FACTORIES = {"v1": V1Reranker, "bge": BGEReranker}


def get_reranker(which: str | None = None) -> RerankerStrategy:
    """Selects per RAG_RERANKER; if unavailable / unknown name -> PassthroughReranker (original order)."""
    from .. import config
    config.reload()
    name = (which or config.RAG_RERANKER or "off").strip().lower()
    cls = _FACTORIES.get(name)
    if cls is None:
        return PassthroughReranker()
    r = cls()
    return r if r.available else PassthroughReranker()
