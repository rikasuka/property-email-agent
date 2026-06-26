"""RAG: ChromaDB vector retrieval + BM25 keyword hybrid + simple reranking.

Corresponds to revision note V.5 (RAG is the part most needing strengthening):
  - embedding: ChromaDB's DefaultEmbeddingFunction -- actually ONNX all-MiniLM-L6-v2
    (English-centric, [NOT] truly multilingual, [NOT] sentence-transformers). Multilingual
    (CN/JP/KR) recall relies mainly on BM25's CJK character-level tokenization below; the
    vector part only supplements semantic neighbors. This must be stated truthfully -- do not
    claim "multilingual embedding" in docs when it is not (engineering honesty red line).
  - Hybrid retrieval: vector recall + BM25 keyword recall (proper nouns/IDs/names rely on it).
  - Reranking: Cross-Encoder fine reranking (if sentence-transformers' cross-encoder is
    installed; skip if not, demo not blocked).
  - Similarity threshold + top-k: below threshold returns nothing.
  - Citation tracing: each item carries a source.

Robustness:
  - ChromaDB unavailable -> fall back to pure BM25 (demo still runs).
  - embedding model load failure -> fall back to BM25.
  - verify_demo.py checks the knowledge base is non-empty before startup.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
from collections import Counter
from math import log
from pathlib import Path

logger = logging.getLogger("rag")

DATA_DIR = Path(os.getenv("RAG_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
CHROMA_PATH = str(DATA_DIR / "chroma_db")
SIM_THRESHOLD = 0.35    # Similarity threshold (after normalization); below it, nothing is returned
TOP_K = 5

# --------------------------------------------------------------------------- #
# Knowledge base loading: load data/{faq,cases,...}/*.jsonl into Chroma + BM25 index
# --------------------------------------------------------------------------- #

_CLIENT = None
_BM25_DOCS: list[dict] = []   # [{id, text, source, category}]
_BM25_AVGDL = 0.0
_BM25_DF: Counter = Counter()
_BM25_N = 0


def _load_jsonl(path: Path) -> list[dict]:
    import json
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except Exception:  # noqa: BLE001
                continue
    return out


def _doc_text(rec: dict) -> str:
    """Combine a record into searchable text."""
    parts = [str(rec.get(k, "")) for k in ("question", "situation", "answer",
                                           "handling", "body", "body_with_placeholders")]
    return " ".join(p for p in parts if p).strip()


def build_index() -> int:
    """Load all knowledge from data/ and build Chroma + BM25 index. Returns the document count."""
    global _CLIENT, _BM25_DOCS, _BM25_AVGDL, _BM25_DF, _BM25_N
    docs: list[dict] = []
    for sub in ("faq", "cases", "templates"):
        for jf in (DATA_DIR / sub).glob("*.jsonl"):
            for rec in _load_jsonl(jf):
                txt = _doc_text(rec)
                if not txt:
                    continue
                docs.append({
                    "id": rec.get("id", f"{sub}-{len(docs)}"),
                    "text": txt,
                    "source": f"data/{sub}/{jf.name}#{rec.get('id', '')}",
                    "category": rec.get("category", ""),
                })
    _BM25_DOCS = docs
    _BM25_N = len(docs)
    # BM25 statistics
    tokenized = [_tokenize(d["text"]) for d in docs]
    _BM25_DF = Counter()
    for toks in tokenized:
        for t in set(toks):
            _BM25_DF[t] += 1
    _BM25_AVGDL = (sum(len(t) for t in tokenized) / len(tokenized)) if tokenized else 1.0
    # Chroma
    try:
        import chromadb
        _CLIENT = chromadb.PersistentClient(path=CHROMA_PATH)
        coll = _CLIENT.get_or_create_collection("knowledge")
        # Idempotent: add with the same id overwrites
        if docs:
            coll.upsert(
                ids=[d["id"] for d in docs],
                documents=[d["text"] for d in docs],
                metadatas=[{"source": d["source"], "category": d["category"]} for d in docs],
            )
        logger.info("Chroma index built: %d docs.", len(docs))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chroma unavailable (%s); falling back to BM25-only.", exc)
        _CLIENT = None
    return len(docs)


def knowledge_base_status() -> dict:
    """Called by verify_demo.py: whether the knowledge base is ready."""
    return {
        "doc_count": len(_BM25_DOCS),
        "chroma_ready": _CLIENT is not None,
        "data_dir": str(DATA_DIR),
    }


# --------------------------------------------------------------------------- #
# Retrieval: vector + BM25 hybrid, then optional reranking
# --------------------------------------------------------------------------- #

_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    # Simple tokenization: Latin by word, CJK by character (sufficient for CN/JP; Korean by syllable)
    toks: list[str] = []
    for m in _TOKEN_RE.findall(text.lower()):
        if any('一' <= c <= '鿿' or '぀' <= c <= 'ヿ' or
               '가' <= c <= '힯' for c in m):
            toks.extend(list(m))
        else:
            toks.append(m)
    return toks


def _bm25_scores(query: str, k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
    q_terms = _tokenize(query)
    scores = [0.0] * len(_BM25_DOCS)
    for i, doc in enumerate(_BM25_DOCS):
        dl = len(_tokenize(doc["text"]))
        tf = Counter(_tokenize(doc["text"]))
        for qt in q_terms:
            if qt not in tf:
                continue
            df = _BM25_DF.get(qt, 0)
            idf = log((_BM25_N - df + 0.5) / (df + 0.5) + 1)
            denom = tf[qt] * (k1 + 1) / (tf[qt] + k1 * (1 - b + b * dl / _BM25_AVGDL))
            scores[i] += idf * denom
    return list(enumerate(scores))


def _vector_search(query: str, top_k: int) -> list[tuple[int, float]]:
    """Chroma vector retrieval. Returns empty on failure (BM25 falls back)."""
    if _CLIENT is None:
        return []
    try:
        coll = _CLIENT.get_collection("knowledge")
        res = coll.query(query_texts=[query], n_results=top_k * 2)
        ids = res.get("ids", [[]])[0]
        dists = res.get("distances", [[]])[0]
        id_to_idx = {d["id"]: i for i, d in enumerate(_BM25_DOCS)}
        out = []
        for did, dist in zip(ids, dists):
            idx = id_to_idx.get(did)
            if idx is not None:
                # Chroma returns distance (smaller is more similar); convert to similarity (larger is more similar)
                out.append((idx, 1.0 / (1.0 + dist)))
        return out
    except Exception as exc:  # noqa: BLE001
        logger.warning("vector search failed (%s); BM25 only.", exc)
        return []


# Cross-Encoder singleton: previously every retrieve() created a new one, triggering ~1-2s cold
# start (model load); querying several items in a row in the demo would stutter. Hoisted to
# module level, reused after first load.
_RERANKER = None
_RERANK_TRIED = False  # After one load attempt, never retry (don't retry on every retrieve even on failure -> performance cliff)


def _rerank_enabled() -> bool:
    """Cross-Encoder reranking is off by default (OPT-IN).

    Reason for default off: cross-encoder/ms-marco-MiniLM-L-6-v2 is ~80MB; the first retrieve
    triggers a HuggingFace download; on a demo machine without network this will hang/flake.
    Vector recall (BM25 + Chroma cosine) is enough for the demo; reranking is a nice-to-have,
    enable it explicitly: export ENABLE_RERANK=1 (and cache the model in advance).
    """
    return os.getenv("ENABLE_RERANK", "0") == "1"


def _get_reranker():
    """Lazily load the cross-encoder singleton. On failure (not installed / not cached / offline), set _RERANK_TRIED and return None thereafter."""
    global _RERANKER, _RERANK_TRIED
    if _RERANKER is not None or _RERANK_TRIED:
        return _RERANKER
    _RERANK_TRIED = True  # Mark first: regardless of success or failure, no retry in this process
    from sentence_transformers import CrossEncoder
    _RERANKER = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _RERANKER


def _rerank(query: str, candidates: list[dict]) -> list[dict]:
    """Optional Cross-Encoder reranking. Off by default (ENABLE_RERANK); used only when enabled and sentence-transformers is installed, otherwise returns in original order."""
    if not _rerank_enabled():
        return candidates
    try:
        model = _get_reranker()
        if model is None:  # Load failed before (not installed / not cached / offline) -> return in original order
            return candidates
        pairs = [(query, c["content"]) for c in candidates]
        scores = model.predict(pairs)
        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)
        candidates.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
    except Exception:  # noqa: BLE001 - reranking is a bonus; any failure degrades gracefully (return in original order)
        pass
    return candidates


def retrieve(query: str, category: str = "", top_k: int = TOP_K) -> list[dict]:
    """Hybrid retrieval + reranking + threshold filtering. Returns [{content, source, similarity}]."""
    if not _BM25_DOCS:
        build_index()
    if not _BM25_DOCS:
        return []

    # Recall: vector top 2k + BM25 top 2k, merge and dedupe
    vec = _vector_search(query, top_k)
    bm = _bm25_scores(query)
    bm = sorted(bm, key=lambda x: x[1], reverse=True)[: top_k * 2]

    # Fusion strategy = normalized max-fusion ([NOT] RRF): take the union of both recall paths,
    # keeping each document's higher normalized score; BM25 is normalized by its own max and
    # capped at 0.9 so vector recall wins on ties.
    # Truthful disclosure: this is max-fusion, not Reciprocal Rank Fusion (RRF). The earlier
    # doc/wording that mislabeled it "RRF k=60" is wrong -- canonical RRF 1/(60+rank)≈0.016 <
    # SIM_THRESHOLD (0.35) would filter retrieve() to empty. External headline reads
    # "BM25 (in-house Okapi) + vector normalized max-fusion".
    max_bm = max((s for _, s in bm), default=1.0) or 1.0
    seen: dict[int, float] = {}
    for idx, sim in vec:
        seen[idx] = max(seen.get(idx, 0), sim)
    for idx, score in bm:
        norm = min(score / max_bm, 1.0) * 0.9  # BM25 weight slightly lower than vector
        seen[idx] = max(seen.get(idx, 0), norm)

    candidates = []
    for idx, sim in seen.items():
        doc = _BM25_DOCS[idx]
        # Optional: filter by category (prefer same category), but no hard filter to avoid missing recall
        cat_boost = 0.05 if category and doc["category"] == category else 0.0
        candidates.append({"content": doc["text"], "source": doc["source"],
                           "similarity": round(min(sim + cat_boost, 1.0), 3),
                           "_doc_idx": idx})

    # Threshold filtering
    candidates = [c for c in candidates if c["similarity"] >= SIM_THRESHOLD]
    # Reranking (optional)
    candidates = _rerank(query, candidates)
    # Take top_k, clean up internal fields
    candidates = candidates[:top_k]
    for c in candidates:
        c.pop("_doc_idx", None)
    return candidates
