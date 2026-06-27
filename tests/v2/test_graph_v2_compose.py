"""P1-7:A6 CRAG grade→HITL single conditional edge (graph composition) tests.

Core invariants:
1. V2AgentState inherits all v1 channels (including degraded via Annotated[bool,_or_reducer]) and adds a grade channel.
2. node_grade_documents: empty rag_context → score=0 (insufficient); high sim+coverage → sufficient. Zero LLM.
3. after_grade: GRADE_MODE=disabled → always generate (=v1); enabled → insufficient escalates to human_approval.
4. build_graph_v2 rebuilds the topology: reuses all 10 v1 nodes as atoms, only changing rag→generate to rag→grade→(sufficient→generate|insufficient→human).
5. End-to-end: disabled runs a real email through to generate (draft non-empty); enabled+empty retrieval → grade insufficient → skip generate, go to human.
   The latter also proves V2AgentState's grade channel is persisted (after_grade can read grade_sufficient=False) —
   if the channel is not declared correctly, grade_sufficient is always None→defaults True→always generate, and the test fails to expose it.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2.nodes.grade import (V2AgentState, _coverage, after_grade,
                                node_grade_documents)
from src.workflow import AgentState


# ---------- Unit: V2AgentState inheritance ----------

def test_v2agent_state_inherits_v1_and_adds_grade_channels():
    """V2AgentState has all v1 channels (inherited) plus new grade channels.

    TypedDict does not support issubclass/instance checks (typing raises TypeError), so we only verify __annotations__
    merges v1 channels + v2 additions.
    """
    hints = set(V2AgentState.__annotations__.keys())
    # v1 channels inherited (key: degraded / rag_context / timeline must be present)
    assert {"rag_context", "degraded", "timeline", "email_text"} <= hints
    # v2 additions
    assert {"grade_score", "grade_sufficient"} <= hints


# ---------- Unit: grading ----------

def test_node_grade_empty_docs_is_insufficient():
    out = node_grade_documents({"rag_context": [], "email_text": "x"})
    assert out["grade_score"] == 0.0
    assert out["grade_sufficient"] is False


def test_node_grade_missing_docs_is_insufficient():
    out = node_grade_documents({})                # rag_context missing
    assert out["grade_score"] == 0.0
    assert out["grade_sufficient"] is False


def test_node_grade_high_sim_and_coverage_is_sufficient():
    docs = [{"content": "水漏れ 修繕 対応 訪問", "similarity": 0.9}]
    out = node_grade_documents({"rag_context": docs, "email_text": "水漏れの修繕 連絡"})
    assert out["grade_score"] > 0.0
    assert out["grade_sufficient"] is True


def test_coverage_zero_when_no_overlap():
    assert _coverage("宇宙旅行 火星", [{"content": "水漏れ 修繕", "similarity": 0.9}]) == 0.0


def test_node_grade_appends_timeline():
    st = {"rag_context": [], "email_text": "x", "timeline": []}
    node_grade_documents(st)
    steps = [t["step"] for t in st["timeline"]]
    assert "grade_documents" in steps


# ---------- Unit: after_grade routing ----------

def test_after_grade_disabled_always_generate(monkeypatch):
    monkeypatch.setenv("GRADE_MODE", "disabled")
    # even with grade_sufficient=False, disabled always goes to generate (=v1)
    assert after_grade({"grade_sufficient": False}) == "generate"
    assert after_grade({"grade_sufficient": True}) == "generate"


def test_after_grade_enabled_routes_on_sufficiency(monkeypatch):
    monkeypatch.setenv("GRADE_MODE", "enabled")
    assert after_grade({"grade_sufficient": False}) == "human_approval"
    assert after_grade({"grade_sufficient": True}) == "generate"
    # grade_sufficient absent → defaults True (non-blocking, avoids accidental human handoff on missing field)
    assert after_grade({}) == "generate"


# ---------- Graph composition: compile ----------

def test_build_graph_v2_compiles():
    from src.v2.graph import build_graph_v2
    g = build_graph_v2()
    assert callable(getattr(g, "invoke", None))      # compiled graph is callable


def test_build_graph_v2_hitl_compiles(tmp_path, monkeypatch):
    from src.v2.graph import build_graph_v2_hitl
    monkeypatch.setenv("CHECKPOINT_DB", str(tmp_path / "cp.sqlite"))
    g = build_graph_v2_hitl()
    assert callable(getattr(g, "invoke", None))


# ---------- End-to-end: disabled goes to generate ----------

def _clean_email():
    """t-001: clean Japanese repair email (baseline case, passes injection/low-confidence, reaches rag→generate normally)."""
    return ("お世話になっております。今朝から部屋の蛇口から水が漏れています。"
            "至急対応をお願いします。")


def test_graph_v2_disabled_reaches_generate(monkeypatch):
    """GRADE_MODE=disabled → grade always→generate; a real email runs to generate (draft non-empty)."""
    from src.llm_provider import DeterministicProvider
    from src.v2.graph import build_graph_v2
    monkeypatch.setenv("GRADE_MODE", "disabled")
    g = build_graph_v2()
    st = g.invoke({"email_text": _clean_email(), "email_id": "t-001",
                   "timeline": [], "degraded": False,
                   "__provider__": DeterministicProvider()})
    steps = [t["step"] for t in st.get("timeline", [])]
    assert "grade_documents" in steps                # grade node ran
    assert "draft_generation" in steps               # grade→generate edge effective (v1 step name)
    assert st.get("draft")                           # Deterministic produced a draft


# ---------- End-to-end: enabled + empty retrieval → grade insufficient → skip generate, go to human ----------

def test_graph_v2_enabled_insufficient_skips_generate(monkeypatch):
    """enabled + empty rag_context → grade insufficient → human_approval, generate is skipped.

    Also proves V2AgentState's grade_sufficient channel is persisted: after_grade can read False.
    """
    import src.v2.graph as v2graph
    from src.llm_provider import DeterministicProvider

    def _empty_rag(state):
        return {"rag_context": [], "rag_sufficient": False, "degraded": True}

    monkeypatch.setattr(v2graph, "node_rag", _empty_rag)    # force empty retrieval
    monkeypatch.setenv("GRADE_MODE", "enabled")

    g = v2graph.build_graph_v2()
    st = g.invoke({"email_text": _clean_email(), "email_id": "t-002",
                   "timeline": [], "degraded": False,
                   "__provider__": DeterministicProvider()})
    steps = [t["step"] for t in st.get("timeline", [])]
    # grade marked insufficient
    grade_step = next((t for t in st["timeline"] if t["step"] == "grade_documents"), None)
    assert grade_step is not None
    assert grade_step["output"]["grade_sufficient"] is False
    assert "INSUFFICIENT" in grade_step["note"]
    # generate skipped (went to human_approval)
    assert "draft_generation" not in steps
    assert st.get("draft") in (None, "")             # generate did not run, no draft


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
