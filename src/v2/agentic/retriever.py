"""V2Retriever: wrap retrieve_v2 as a LangChain BaseRetriever (single source of truth).

INTENT (why this exists, what it deliberately avoids):
    LangChain's adaptive-RAG reference uses a retriever (often a VectorStore retriever or a
    create_retriever_tool over one). We do NOT build a second index (e.g. langchain-chroma with its
    own embedding) — that would diverge from retrieve_v2's hybrid BM25+registry-embedding+fusion+
    rerank pipeline and could mismatch embeddings vs the curated multilingual FAQ. Instead we wrap
    the EXISTING single source of truth (retrieve_v2) behind the LangChain BaseRetriever contract,
    so:
      - the adaptive cycle reuses the exact same retrieval the rest of v2 uses (no drift, no double
        embedding cost);
      - we still get LangChain interop (create_retriever_tool, .invoke, .get_relevant_documents) for
        free, matching the reference topology's shape.

Degradation discipline: _get_relevant_documents NEVER raises — retrieve_v2 failure or empty corpus
returns [] (so the relevance-grade cycle then routes to rewrite+re-retrieve, exactly the corrective
behavior we want, instead of crashing the graph).
"""
from __future__ import annotations

import logging

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from ..rag.retrieve import retrieve_v2

logger = logging.getLogger("v2.agentic.retriever")


class V2Retriever(BaseRetriever):
    """LangChain BaseRetriever backed by retrieve_v2.

    Fields are pydantic v2 model fields (BaseRetriever is a pydantic Serializable). Only plain types
    (str/int) are stored; retrieve_v2 is imported and called inside the method, NOT held as a field,
    so we avoid pydantic arbitrary-type concerns and always call the live function.
    """

    category: str = ""
    k: int = 5

    def _get_relevant_documents(self, query, *, run_manager=None, **kwargs):  # type: ignore[override]
        # run_manager is the LangChain callback manager; we do not need it but must accept it.
        if not query:
            return []
        try:
            hits = retrieve_v2(str(query), category=self.category, top_k=self.k)
        except Exception as exc:  # noqa: BLE001 - never let retrieval crash the graph
            logger.warning("retrieve_v2 raised (%s); returning [] so the cycle can rewrite+retry", exc)
            return []
        return [
            Document(page_content=str(h.get("content", "")),
                     metadata={"source": h.get("source", ""), "similarity": h.get("similarity", 0.0)})
            for h in hits
        ]


def node_retrieve_v2(state) -> dict:
    """Adaptive-cycle retrieval node: read retrieval_query, run retrieve_v2, write rag_context.

    Why a dedicated node (not just V2Retriever.invoke inline): the corrective loop must be able to
    retrieve on a REWRITTEN query each iteration, and v1 node_rag hardcodes the query to the raw
    email text (v1 is frozen), so it cannot be reused here. This node reads `retrieval_query` (set
    by node_route_question / node_transform_query), falling back to the raw email on first entry.

    Timeline step name is "rag_retrieval" (same as v1 node_rag) so existing test assertions on the
    step name keep working; the note field distinguishes the adaptive variant.
    """
    from .. import config
    config.reload()

    query = state.get("retrieval_query") or state.get("email_text", "")
    category = state.get("classification", {}).get("category", "Other")
    # Route through V2Retriever (the LangChain-typed single-source adapter) so the production path and
    # the parity test exercise the SAME wrapper. V2Retriever swallows retrieve_v2 failures -> [].
    retriever = V2Retriever(category=category, k=5)
    docs = retriever.invoke(query)
    hits = [{"content": d.page_content, "source": d.metadata.get("source", ""),
             "similarity": d.metadata.get("similarity", 0.0)} for d in docs]

    state.setdefault("timeline", []).append({
        "step": "rag_retrieval",
        "input_summary": query[:120],
        "output": {"hits": len(hits), "results": hits, "query": query},
        "latency_ms": 0.0,
        "degraded": len(hits) == 0,
        "note": "adaptive retrieve_v2 (single source of truth)",
    })
    return {"rag_context": hits}
