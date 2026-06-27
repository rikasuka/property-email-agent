"""V2Retriever + node_retrieve_v2 tests: single-source-of-truth invariants.

Proves (core principle: verify, don't store doubt as conclusions):
1. V2Retriever.invoke output is item-for-item identical to retrieve_v2 (no second index, no drift).
2. Empty query -> [] and NEVER raises (cycle can route to rewrite+retry instead of crashing).
3. node_retrieve_v2 writes rag_context + a timeline step named "rag_retrieval" (same name as v1
   node_rag, so existing step-name assertions keep working).
4. A retrieve_v2 failure degrades to [] (not an exception).
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

JA_QUERY = "キッチンの蛇口から水が漏れています。修理をお願いします。"


def _reset():
    import src.llm_provider as lp
    import src.v2 as v2
    lp._PROVIDER = None
    v2.reset_provider_v2_cache()
    v2.config.reload()


def test_retriever_parity_with_retrieve_v2(monkeypatch):
    """V2Retriever.invoke(q) page_content == retrieve_v2(q) content, item for item."""
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    _reset()
    from src.v2.agentic.retriever import V2Retriever
    from src.v2.rag.retrieve import retrieve_v2
    r = V2Retriever(category="Repair", k=5)
    docs = r.invoke(JA_QUERY)
    hits = retrieve_v2(JA_QUERY, category="Repair", top_k=5)
    assert len(docs) == len(hits)
    assert all(d.page_content == h["content"] for d, h in zip(docs, hits))
    assert all(d.metadata["source"] == h["source"] for d, h in zip(docs, hits))
    assert all(abs(d.metadata["similarity"] - h["similarity"]) < 1e-9 for d, h in zip(docs, hits))


def test_retriever_empty_query_no_raise(monkeypatch):
    """Empty query -> [] (never raises)."""
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    _reset()
    from src.v2.agentic.retriever import V2Retriever
    assert V2Retriever().invoke("") == []
    assert V2Retriever().invoke(None) == []


def test_node_retrieve_v2_writes_context_and_timeline(monkeypatch):
    """node_retrieve_v2 writes rag_context and a 'rag_retrieval' timeline step."""
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    _reset()
    from src.v2.agentic.retriever import node_retrieve_v2
    st = {"retrieval_query": JA_QUERY, "classification": {"category": "Repair"}, "timeline": []}
    out = node_retrieve_v2(st)
    assert isinstance(out["rag_context"], list) and len(out["rag_context"]) >= 1
    assert st["timeline"][0]["step"] == "rag_retrieval"


def test_node_retrieve_v2_degrades_on_failure(monkeypatch):
    """A retrieve_v2 exception degrades to [] inside the node (graph must not crash)."""
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    _reset()
    import src.v2.agentic.retriever as rec
    # force retrieve_v2 to raise; the node must swallow it and return empty context
    monkeypatch.setattr(rec, "retrieve_v2", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    st = {"retrieval_query": JA_QUERY, "classification": {"category": "Repair"}, "timeline": []}
    out = rec.node_retrieve_v2(st)
    assert out["rag_context"] == []
    assert st["timeline"][0]["degraded"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
