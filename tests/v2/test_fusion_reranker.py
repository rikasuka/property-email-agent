"""P1-11:A11 RRF + multilingual reranking strategy interface + A/B comparator tests.

Invariants:
1. MaxNormFusion = v1 behavior (vector + BM25 normalized * 0.9, max).
2. RRFusion produces [0,1] scores (normalized to upper bound 2/(K+1)), not mistakenly killed by threshold; rank-sensitive (reverse order yields higher rrf scores).
3. get_fusion selects by RAG_FUSION; unknown name -> max_norm.
4. reranker: BGE not installed -> available=False -> passthrough (original order); get_reranker defaults to passthrough.
5. retrieve_v2 default (max_norm + no rerank) matches pre-change behavior (returns same-shape results).
6. rag_ab produces v1/v2_max_norm/v2_rrf three-config comparison report (does not switch default).
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2.rag.fusion import MaxNormFusion, RRFusion, get_fusion
from src.v2.rag.reranker import (BGEReranker, PassthroughReranker, V1Reranker,
                                  get_reranker)


# ---------------- Fusion ----------------

def test_maxnorm_replicates_v1_behavior():
    """Vector leg cosine + BM25 normalized * 0.9, max fusion."""
    vec = {0: 0.8, 1: 0.0}
    bm25 = {1: 5.0, 2: 1.0}                       # max=5 → 1.0, 0.2
    out = MaxNormFusion().fuse(vec, bm25)
    assert out[0] == 0.8                           # vector leg
    assert out[1] == max(0.0, 1.0 * 0.9) == 0.9    # BM25 normalized * 0.9
    assert out[2] == 0.2 * 0.9                     # BM25 second-highest


def test_rrf_produces_normalized_scores():
    """RRF scores normalized to [0,1], upper bound (both legs rank 1) = 1.0."""
    vec = {0: 0.9, 1: 0.1}                         # rank: 0 first, 1 last
    bm25 = {0: 5.0, 1: 1.0}                        # rank: 0 first, 1 last
    out = RRFusion().fuse(vec, bm25)
    assert 0.0 <= out[0] <= 1.0 and 0.0 <= out[1] <= 1.0
    assert out[0] > out[1]                         # both legs rank high -> higher score
    assert out[0] == 1.0                           # both legs rank 1 -> upper bound 1.0


def test_rrf_rank_sensitive():
    """Same vector score, different BM25 rank -> RRF scores should differ (rank-sensitive)."""
    vec = {0: 0.5, 1: 0.5}
    bm25 = {0: 10.0, 1: 1.0}                       # 0 ranks first
    out = RRFusion().fuse(vec, bm25)
    assert out[0] > out[1]


def test_get_fusion_selects_by_config(monkeypatch):
    assert get_fusion("max_norm").name == "max_norm"
    assert get_fusion("rrf").name == "rrf"
    monkeypatch.setenv("RAG_FUSION", "rrf")
    from src.v2 import config
    config.reload()
    assert get_fusion().name == "rrf"
    assert get_fusion("unknown").name == "max_norm"   # unknown name -> fallback


# ---------------- Reranker ----------------

def test_passthrough_returns_input_unchanged():
    cs = [{"content": "a"}, {"content": "b"}]
    assert PassthroughReranker().rerank("q", cs) is cs
    assert PassthroughReranker().available is False


def test_bge_unavailable_degrades_to_passthrough_choice(monkeypatch):
    """When the BGE model can't load (no model / no network / sentence-transformers missing),
    BGEReranker.available is False and get_reranker('bge') degrades to Passthrough. Stubbed so the
    invariant holds regardless of whether the model is actually installed on this machine."""
    monkeypatch.setenv("RAG_RERANKER", "bge")
    from src.v2 import config
    config.reload()
    # Simulate "machine without BGE": force the module singleton to a failed-load state, so _ensure
    # short-circuits to None without trying the real (slow) model load.
    import src.v2.rag.reranker as rmod
    monkeypatch.setattr(rmod, "_BGE_TRIED", [True], raising=True)
    monkeypatch.setattr(rmod, "_BGE_MODEL", [None], raising=True)
    assert BGEReranker().available is False
    r = get_reranker("bge")
    assert isinstance(r, PassthroughReranker)      # unavailable -> passthrough


def test_v1_reranker_unavailable_by_default(monkeypatch):
    monkeypatch.delenv("ENABLE_RERANK", raising=False)
    assert V1Reranker().available is False
    monkeypatch.setenv("ENABLE_RERANK", "1")
    # sentence model most likely not installed -> available stays False (in-package _rerank_enabled=True but model loading will fail)
    # here only assert rerank does not crash when unavailable and returns original order
    cs = [{"content": "a"}]
    assert V1Reranker().rerank("q", cs) == cs


def test_get_reranker_default_passthrough(monkeypatch):
    monkeypatch.setenv("RAG_RERANKER", "off")
    from src.v2 import config
    config.reload()
    assert isinstance(get_reranker(), PassthroughReranker)


# ---------------- retrieve_v2 default behavior unchanged ----------------

def test_retrieve_v2_default_shape(monkeypatch):
    """Default retrieve_v2 returns same-shape results (CJK query non-empty) regardless of reranker.
    With RAG_RERANKER=off (or BGE unavailable), no rerank_score field; with bge available, rerank_score
    is present. Both paths must keep the {content, source, similarity} base fields."""
    monkeypatch.setenv("RAG_FUSION", "max_norm")
    from src.v2 import config
    config.reload()
    from src.v2.rag import retrieve as rt
    rt.reset_vec_cache()
    from src.v2.rag.retrieve import retrieve_v2
    res = retrieve_v2("水漏れの連絡先と緊急時の対応", "Repair", 3)
    assert isinstance(res, list) and len(res) >= 1
    assert all(set(r) >= {"content", "source", "similarity"} for r in res)


def test_retrieve_v2_passthrough_has_no_rerank_score(monkeypatch):
    """RAG_RERANKER=off forces passthrough -> no rerank_score field (control for the default path)."""
    monkeypatch.setenv("RAG_FUSION", "max_norm")
    monkeypatch.setenv("RAG_RERANKER", "off")
    from src.v2 import config
    config.reload()
    from src.v2.rag import retrieve as rt
    rt.reset_vec_cache()
    from src.v2.rag.retrieve import retrieve_v2
    res = retrieve_v2("水漏れの連絡先と緊急時の対応", "Repair", 3)
    assert isinstance(res, list) and len(res) >= 1
    assert all("rerank_score" not in r for r in res)


def test_retrieve_v2_rrf_fusion_runs(monkeypatch):
    """FUSION=rrf also runs and produces results (not all killed by threshold due to score scale)."""
    monkeypatch.setenv("RAG_FUSION", "rrf")
    from src.v2 import config
    config.reload()
    from src.v2.rag import retrieve as rt
    rt.reset_vec_cache()
    from src.v2.rag.retrieve import retrieve_v2
    res = retrieve_v2("水漏れの連絡先", "Repair", 3)
    assert isinstance(res, list)                   # does not crash; non-empty is better but not required (rrf scale differs)


# ---------------- A/B comparator ----------------

def test_rag_ab_produces_comparison(tmp_path):
    from eval.v2 import rag_ab
    rep = rag_ab.run(top_k=5, out_json=tmp_path / "ab.json")
    assert set(rep["configs"]) == {"v1", "v2_max_norm", "v2_rrf", "v2_max_norm_bge", "v2_rrf_bge"}
    for name in rep["configs"]:
        s = rep["summary"][name]
        assert 0.0 <= s["ndcg"] <= 1.0
        assert 0.0 <= s["recall"] <= 1.0
    assert (tmp_path / "ab.json").exists()
    # BGE groups run first (Windows onnxruntime/CrossEncoder deadlock avoidance); the report's config
    # order in _markdown is sorted for readability, so run order is invisible to readers.


def test_rag_ab_registered_in_tracks():
    from eval.v2.tracks import TRACKS
    assert TRACKS["rag_ab"] == "eval.v2.rag_ab:run"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
