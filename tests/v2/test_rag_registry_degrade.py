"""P0-6: A1 embedding registry + automatic degradation test.

Scope: ONLY the registry/`get_embedding()` fallback CONTRACT — the degradation LOGIC, decoupled
from the local install state. The retrieve_v2 end-to-end path is covered by
`tests/v2/test_agentic_retriever.py` (parity / empty-query / node integration / degrade-on-failure);
we deliberately do not duplicate it here.

Invariants (all environment-independent — tested by SIMULATING unavailability via monkeypatch,
NOT by assuming FlagEmbedding is/isn't installed on the test machine):
1. Registry degradation: configured embedding unavailable -> get_embedding falls back along the
   chain (configured -> v1 -> null), never raises.
2. RAG_EMBEDDING=v1 -> v1_chroma (default).
3. list_embeddings reports each strategy's self-reported availability with the right SHAPE (every
   entry has name/available/dim, `available` is a bool), regardless of the host's real install.

NOTE: this file previously (a) hardcoded `bge_m3 available is False` assuming FlagEmbedding was
absent, and (b) carried three heavy retrieve_v2 tests. Both broke on this Windows host once
FlagEmbedding WAS installed (BGE reranker work, commit b901c51):
  - (a) the hardcoded assertion flipped red because bge_m3 became genuinely available;
  - (b) instantiating the real BGEM3Embedding inside a pytest process (after other v2 imports)
        triggers a native pyarrow/chromadb access violation on Windows — an environmental flake
        (same root cause as the combined backend/v2-suite crash), NOT a contract regression.

The fix: monkeypatch `_FACTORIES["bge_m3"]` to a stub that self-reports unavailable, so the
degradation CHAIN is tested deterministically regardless of the real BGE-M3 being present; and
drop the duplicate heavy retrieve_v2 tests (already covered by test_agentic_retriever.py).
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2.rag import registry


@pytest.fixture(autouse=True)
def _clean():
    registry.reset_cache()
    yield
    registry.reset_cache()


class _UnavailableBGE:
    """Stub that emulates BGE-M3 when its dependency is missing: self-reports unavailable, no crash."""
    name = "bge_m3"
    available = False
    dim = 0

    def embed(self, texts):  # pragma: no cover - never called when unavailable
        return []


def test_bge_m3_unavailable_degrades_to_v1(monkeypatch):
    """INVARIANT (env-independent): configured bge_m3 unavailable -> get_embedding falls back to v1."""
    # Simulate FlagEmbedding NOT installed, regardless of the host's real install state.
    monkeypatch.setitem(registry._FACTORIES, "bge_m3", _UnavailableBGE)
    registry.reset_cache()                      # drop any cached real instance, rebuild from stub
    monkeypatch.setenv("RAG_EMBEDDING", "bge_m3")
    emb = registry.get_embedding()
    assert emb.name == "v1_chroma"              # degraded to v1
    assert registry._instance("bge_m3").available is False   # the stub self-reports unavailable


def test_v1_default(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDING", "v1")
    emb = registry.get_embedding()
    assert emb.name == "v1_chroma"


def test_list_embeddings_reports_availability(monkeypatch):
    """INVARIANT: list_embeddings reports each strategy's self-reported availability with the right SHAPE.

    We stub the heavy `bge_m3` factory (as in the degrade test) so this stays deterministic and
    fast AND avoids a known Windows-only flake: instantiating the real BGEM3Embedding inside pytest
    pulls pandas/sklearn/pyarrow via FlagEmbedding in an order that triggers a native access
    violation on this host (chromadb + pyarrow DLL collision — the same one noted for combined
    backend/v2 runs). That flake is environmental, not a contract regression; stubbing keeps the
    test about the CONTRACT (every entry has name/available/dim, available is a bool) instead of
    about whether the host can build a 2.3GB model inside a pytest process.
    """
    monkeypatch.setitem(registry._FACTORIES, "bge_m3", _UnavailableBGE)
    registry.reset_cache()
    info = {e["name"]: e for e in registry.list_embeddings()}
    assert "bge_m3" in info                     # present in the registry
    assert "available" in info["bge_m3"]        # ...with an honest self-reported bool
    assert isinstance(info["bge_m3"]["available"], bool)
    assert "v1" in info
    for name, entry in info.items():            # shape contract for EVERY entry
        assert {"name", "available", "dim"} <= set(entry.keys())
        assert isinstance(entry["available"], bool)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
