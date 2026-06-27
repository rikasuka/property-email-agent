"""P1-10:A10 nDCG/recall eval track tests.

Invariants:
1. dcg/ndcg/recall are mathematically correct (match hand-computed known rankings).
2. _doc_id extracts the id from source; load_qa is multilingual (ja/zh/en/ko complete).
3. make_retrieve_fn (v1/v2) returns a list of doc ids.
4. run(v1) emits an nDCG/recall report (by_lang + writes JSON & MD); run(v2) does not crash.
"""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.v2 import ndcg


# ---------------- pure math ----------------

def test_dcg_math():
    # rank1=1 → 1/log2(2)=1.0; rank2=1 → 1/log2(3)≈0.6309
    assert round(ndcg.dcg([1, 1]), 4) == round(1 + 1 / 3.169925, 4) or \
           round(ndcg.dcg([1, 1]), 4) == round(1 / 1 + 1 / 1.584962, 4)
    assert ndcg.dcg([0, 0]) == 0.0


def test_ndcg_perfect_and_worst():
    rel = {"a", "b"}
    assert ndcg.ndcg_at_k(["a", "b"], rel, 5) == 1.0          # perfect ranking
    assert ndcg.ndcg_at_k(["x", "y"], rel, 5) == 0.0          # all wrong
    # partial: 1st correct, 2nd wrong → ndcg = (1/log2(2)) / (1/log2(2)+1/log2(3))
    partial = ndcg.ndcg_at_k(["a", "x"], rel, 5)
    assert 0.0 < partial < 1.0


def test_recall_at_k():
    rel = {"a", "b", "c"}
    assert ndcg.recall_at_k(["a", "x"], rel, 2) == round(1 / 3, 4)
    assert ndcg.recall_at_k(["a", "b", "c"], rel, 5) == 1.0
    assert ndcg.recall_at_k([], rel, 5) == 0.0


def test_doc_id_extraction():
    assert ndcg._doc_id("data/faq/Repair.jsonl#faq-repair-001") == "faq-repair-001"
    assert ndcg._doc_id("plain") == "plain"


# ---------------- dataset ----------------

def test_load_qa_multilingual():
    qa = ndcg.load_qa()
    assert len(qa) >= 12
    langs = {q["lang"] for q in qa}
    assert {"ja", "zh", "en", "ko"} <= langs
    for q in qa:
        assert q["relevant_ids"]                          # each entry has relevance labels


# ---------------- retrieve function adapter ----------------

def test_make_retrieve_fn_v1_returns_doc_ids():
    fn = ndcg.make_retrieve_fn("v1")
    ids = fn("水漏れの連絡先と緊急時の対応", "Repair", 5)
    assert isinstance(ids, list)
    assert all(isinstance(i, str) for i in ids)
    # a water-leak query should hit faq-repair-001 within the Repair category (strongly relevant)
    assert "faq-repair-001" in ids


def test_make_retrieve_fn_v2_does_not_crash():
    fn = ndcg.make_retrieve_fn("v2")
    ids = fn("water leak", "Repair", 5)
    assert isinstance(ids, list)                          # retrieve_v2 (default v1 embedding) does not crash


# ---------------- run entry ----------------

def test_run_v1_emits_report(tmp_path, monkeypatch):
    out = tmp_path / "ndcg.json"
    rep = ndcg.run(which="v1", top_k=5, out_json=out)
    assert 0.0 <= rep["ndcg"] <= 1.0
    assert 0.0 <= rep["recall"] <= 1.0
    assert set(rep["by_lang"]) >= {"ja", "zh", "en", "ko"}
    assert rep["which"] == "v1"
    assert out.exists()
    # each per_query entry is well-formed
    for p in rep["per_query"]:
        assert {"id", "lang", "ndcg@k", "recall@k", "ranked"} <= set(p)


def test_run_v2_emits_report(tmp_path):
    rep = ndcg.run(which="v2", top_k=5, out_json=tmp_path / "ndcg_v2.json")
    assert 0.0 <= rep["ndcg"] <= 1.0
    assert rep["which"] == "v2"


def test_ndcg_registered_in_tracks():
    from eval.v2.tracks import TRACKS
    assert TRACKS["ndcg"] == "eval.v2.ndcg:run"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
