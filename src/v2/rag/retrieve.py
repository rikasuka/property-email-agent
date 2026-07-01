"""retrieve_v2: registry embedding as the vector leg + reuses v1 BM25 for max-fusion.

Relationship to v1 retrieve:
- Same corpus (v1rag._BM25_DOCS) + same BM25 (v1rag._bm25_scores) — single source of truth, v1 unchanged.
- Vector leg switches from v1 chroma built-in embedding to [replaceable embedding] (registry).
  RAG_EMBEDDING=v1 → vector leg equivalent to v1 MiniLM; =bge_m3 (if available) → true multilingual vector,
  and if unavailable the registry has already fallen back to v1 (retrieve_v2 behaves as v1).
- Fusion follows v1's normalized max-fusion ([not] RRF); the RRF strategy interface lands in A11/P1-11.

Access v1rag._BM25_DOCS via the module (rather than from-importing the value): build_index() globally
rebinds _BM25_DOCS, so importing by value would capture the stale empty list → bug. Module access always
returns the current value.

This retrieve is the v2 path (independent of node_rag in the v1 graph); A6/P1-7 wires it into the graph,
A10/P1-10 configures nDCG eval, and A11/P1-11 provides the fusion/reranker strategy interface.
"""
from __future__ import annotations

import logging
import math

from ... import rag as v1rag
from .registry import get_embedding

logger = logging.getLogger("v2.rag.retrieve")

# embedding_name -> {doc_idx: vector}; lazily embed the whole corpus, cached per embedding
_DOC_VECS: dict[str, dict[int, list[float]]] = {}


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _ensure_doc_vectors(emb) -> dict[int, list[float]] | None:
    """Lazily embed the whole corpus (cached by emb.name). If emb is unavailable / embed fails -> None (BM25 only)."""
    if not emb.available:
        return None
    cache = _DOC_VECS.setdefault(emb.name, {})
    docs = v1rag._BM25_DOCS
    missing = [i for i in range(len(docs)) if i not in cache]
    if missing:
        vecs = emb.embed([docs[i]["text"] for i in missing])
        if len(vecs) != len(missing):
            logger.warning("embed 返回数(%d)!= 请求数(%d),放弃向量腿走 BM25",
                           len(vecs), len(missing))
            return None
        for i, v in zip(missing, vecs):
            cache[i] = v
    return cache


def reset_vec_cache() -> None:
    """For tests: clear the document-vector cache."""
    _DOC_VECS.clear()


_BGE_PRELOADED = False


def _preload_bge_if_enabled() -> None:
    """Trigger the BGE reranker model load BEFORE the chromadb ONNX embedding leg runs.

    On Windows, chromadb's onnxruntime and sentence-transformers' CrossEncoder deadlocks if the
    CrossEncoder is loaded AFTER onnxruntime has initialized (C-level DLL conflict; clearing Python
    singletons does not help). Loading BGE first — here, before get_embedding() — sidesteps it. This
    is a no-op when RAG_RERANKER != bge, so non-BGE paths pay nothing. The model is a module singleton
    in reranker.py, so this blocks only on the first retrieve_v2 call of the process.
    """
    global _BGE_PRELOADED
    if _BGE_PRELOADED:
        return
    _BGE_PRELOADED = True
    from .. import config
    config.reload()
    if (config.RAG_RERANKER or "").strip().lower() != "bge":
        return
    from .reranker import get_reranker
    r = get_reranker()                       # forces _ensure() -> CrossEncoder load (or passthrough if unavailable)
    logger.info("BGE reranker preloaded (available=%s) before chromadb ONNX leg", r.available)


def retrieve_v2(query: str, category: str = "", top_k: int | None = None) -> list[dict]:
    """v2 hybrid retrieval: replaceable-embedding vector leg + v1 BM25 leg, strategy fusion + threshold + optional rerank.

    Fusion goes through RAG_FUSION (default max_norm = v1 behavior; =rrf uses A11 RRFusion). Rerank goes through
    RAG_RERANKER (default unavailable -> passthrough, output unchanged). Both strategies are introduced by A11,
    and their default behavior is bit-for-bit identical to before the change.
    Returns [{content, source, similarity}] (same shape as v1 retrieve, for easy A/B comparison).
    """
    # BGE must be loaded BEFORE chromadb touches onnxruntime: on Windows, once chromadb's onnxruntime
    # DLL initializes, a subsequent sentence-transformers CrossEncoder load deadlocks (verified
    # empirically — reversed order works, clearing the Python singleton does not, so it is a C-level DLL
    # conflict). build_index() and get_embedding() both pull in onnxruntime, so this preload must run
    # BEFORE either of them. _preload_bge_if_enabled is a no-op unless RAG_RERANKER=bge, so non-BGE paths
    # are unaffected; the model is a module singleton in reranker.py, so it blocks only once per process.
    _preload_bge_if_enabled()

    if not v1rag._BM25_DOCS:
        v1rag.build_index()
    docs = v1rag._BM25_DOCS
    if not docs:
        return []
    k = top_k or v1rag.TOP_K

    emb = get_embedding()

    # Vector leg (registry embedding; skip if unavailable, BM25 only — same fallback path as v1)
    vector_scores: dict[int, float] = {}
    cache = _ensure_doc_vectors(emb)
    if cache is not None:
        qv = emb.embed([query])
        if qv:
            q = qv[0]
            for i in range(len(docs)):
                vector_scores[i] = _cosine(q, cache[i])

    # BM25 leg (reuses v1; takes top k*2, same basis as before the change)
    bm_raw = sorted(v1rag._bm25_scores(query), key=lambda x: x[1], reverse=True)[: k * 2]
    bm25_scores = {idx: score for idx, score in bm_raw}

    # Fusion (A11 strategy; default max_norm is bit-for-bit identical to the previous max-fusion)
    from .fusion import get_fusion
    seen = get_fusion().fuse(vector_scores, bm25_scores)

    cands = []
    for idx, sim in seen.items():
        doc = docs[idx]
        cat_boost = 0.05 if category and doc["category"] == category else 0.0
        cands.append({"content": doc["text"], "source": doc["source"],
                      "similarity": round(min(sim + cat_boost, 1.0), 3)})
    cands = [c for c in cands if c["similarity"] >= v1rag.SIM_THRESHOLD]
    cands.sort(key=lambda c: c["similarity"], reverse=True)

    # Optional rerank (A11 strategy; default unavailable -> passthrough, order and similarity both unchanged)
    from .reranker import get_reranker
    cands = get_reranker().rerank(query, cands)
    return cands[:k]
