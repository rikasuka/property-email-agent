"""A1/A11 RAG component package: embedding / fusion / reranker registry.

Targets v1 pain points: embedding is English-only (ONNX all-MiniLM-L6-v2), CJK relies on
character-level BM25 fallback; v1 admits it is "not a true multilingual embedding". A1 replaces
it with BGE-M3 (true multilingual); A11 provides strategy interfaces for fusion/reranker
(max-fusion vs RRF).

Registry + strategy (one of the five architecture patterns): embedding/fusion/reranker are all
interfaces, with multiple implementations coexisting (v1/BGE-M3/API/stub), env-based switching +
A/B dual-run (RAG_AB_MODE, feeding eval/v2/rag_ab — A10/P1-10 landing). The v1 implementation is
always registered as fallback; heavy items (BGE-M3 ~2.3GB) auto-degrade to v1 on load failure
without crashing.

The v1 RAG source (src/rag.py) is left unchanged line by line: V1ChromaEmbedding wraps the v1
default implementation (single source of truth), and retrieve_v2 reuses v1's BM25
(_bm25_scores) + corpus (_BM25_DOCS), swapping only the embedding leg.
"""
from .registry import get_embedding, list_embeddings
from .retrieve import retrieve_v2

__all__ = ["get_embedding", "list_embeddings", "retrieve_v2"]
