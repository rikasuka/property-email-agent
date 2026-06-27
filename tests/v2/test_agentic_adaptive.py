"""Adaptive Agentic RAG cycle tests — prove the graph REALLY cycles (not a forward DAG) and terminates.

These are the tests that justify calling this "agentic RAG" rather than the prior CRAG-flavored forward
edge. Each cycle is driven to its negative branch by monkeypatching a node, and we assert the loop
actually fires (transform_query / regenerate) AND terminates at END with no RecursionError.

Core invariants verified (core principle: verify, don't store doubt as conclusions):
- cycle 1 (relevance): empty retrieval -> rewrite + re-retrieve (rag_retrieval >= 2, transform_query fires).
- cycle 2 (hallucination): not-grounded -> regenerate (draft_generation >= 2).
- cycle 3 (answer): not-useful -> rewrite + re-retrieve (transform_query fires again).
- iteration cap: MAX_ITERS=1 + always-irrelevant -> exactly capped, terminates, NO RecursionError.
- no API key -> the web branch never appears and no real LLM is invoked (deterministic stubs only).
- AGENTIC_RAG=off -> the off path uses build_graph_v2 (grade_documents), NOT the adaptive nodes.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

JA_EMAIL = ("件名:水漏れの修理依頼\n"
            "キッチンの蛇口から水が漏れています。修理をお願いします。")


def _reset():
    import src.llm_provider as lp
    import src.v2 as v2
    lp._PROVIDER = None
    v2.reset_provider_v2_cache()
    v2.config.reload()


def _setup_adaptive(monkeypatch, **extra_env):
    """Common env: no keys, deterministic, adaptive on. Returns nothing; caller then patches + builds."""
    for k in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    monkeypatch.setenv("V2_ENABLED", "1")
    monkeypatch.setenv("AGENTIC_RAG", "adaptive")
    monkeypatch.setenv("AGENTIC_RAG_HALLUCINATION_CHECK", "1")
    for k, v in extra_env.items():
        monkeypatch.setenv(k, str(v))
    _reset()


def _build_and_run():
    from src.v2.agentic.adaptive import build_graph_v2_adaptive, adaptive_recursion_limit
    g = build_graph_v2_adaptive()
    state = g.invoke({"email_text": JA_EMAIL, "email_id": "cycle", "timeline": [], "degraded": False},
                     config={"recursion_limit": adaptive_recursion_limit()})
    return state


def _steps(state):
    return [t.get("step") for t in state.get("timeline", [])]


# --------------------------------------------------------------------------- #
# default run: no monkeypatch, no key -> all 3 graders fire, reaches END
# --------------------------------------------------------------------------- #


def test_adaptive_default_runs_to_end(monkeypatch):
    """No key, default stubs: the full adaptive graph reaches END with all 3 graders present."""
    _setup_adaptive(monkeypatch)
    state = _build_and_run()
    steps = _steps(state)
    assert state.get("draft"), f"no draft; steps={steps}"
    for required in ("route_question", "grade_relevance", "draft_generation",
                     "hallucination_grade", "answer_grade"):
        assert required in steps, f"missing {required}; steps={steps}"


# --------------------------------------------------------------------------- #
# cycle 1: relevance -> rewrite + re-retrieve
# --------------------------------------------------------------------------- #


def test_cycle1_relevance_rewrite_reretrieve(monkeypatch):
    """Empty retrieval -> documents_relevant False -> transform_query + re-retrieve (>= 2 retrieves)."""
    _setup_adaptive(monkeypatch)

    def _empty_retrieve(state):
        state.setdefault("timeline", []).append({
            "step": "rag_retrieval", "input_summary": "", "output": {"hits": 0},
            "latency_ms": 0.0, "degraded": True, "note": "fake-empty-for-cycle1"})
        return {"rag_context": []}

    import src.v2.agentic.adaptive as adaptive_mod
    monkeypatch.setattr(adaptive_mod, "node_retrieve_v2", _empty_retrieve)

    state = _build_and_run()
    steps = _steps(state)
    assert "transform_query" in steps
    assert steps.count("rag_retrieval") >= 2          # corrective re-retrieve actually fired
    assert "draft_generation" in steps                # eventually proceeds to generate
    assert state.get("draft")                         # reached END


# --------------------------------------------------------------------------- #
# cycle 2: hallucination -> regenerate
# --------------------------------------------------------------------------- #


def test_cycle2_hallucination_regen(monkeypatch):
    """Not-grounded (then grounded) -> generate runs >= 2 times (regeneration fired)."""
    _setup_adaptive(monkeypatch)
    import src.v2.agentic.nodes as nodes_mod
    calls = {"n": 0}

    def _halluc(state):
        calls["n"] += 1
        grounded = calls["n"] >= 2                    # False first, True after
        state.setdefault("timeline", []).append({
            "step": "hallucination_grade", "input_summary": "",
            "output": {"hallucination_grounded": grounded}, "latency_ms": 0.0,
            "degraded": False, "note": "grounded" if grounded else "not grounded"})
        return {"hallucination_grounded": grounded}

    monkeypatch.setattr(nodes_mod, "node_hallucination_grade", _halluc)
    state = _build_and_run()
    steps = _steps(state)
    assert steps.count("draft_generation") >= 2       # regeneration fired
    assert state.get("draft")


# --------------------------------------------------------------------------- #
# cycle 3: answer -> rewrite + re-retrieve
# --------------------------------------------------------------------------- #


def test_cycle3_answer_rewrite(monkeypatch):
    """Never-useful answer -> transform_query fires again (answer cycle loops back to retrieve)."""
    _setup_adaptive(monkeypatch)
    import src.v2.agentic.nodes as nodes_mod

    def _answer(state):
        state.setdefault("timeline", []).append({
            "step": "answer_grade", "input_summary": "",
            "output": {"answer_useful": False}, "latency_ms": 0.0,
            "degraded": False, "note": "not useful"})
        return {"answer_useful": False}

    monkeypatch.setattr(nodes_mod, "node_answer_grade", _answer)
    state = _build_and_run()
    steps = _steps(state)
    assert steps.count("answer_grade") >= 2           # answer cycle looped
    assert "transform_query" in steps                 # looped back to rewrite
    assert state.get("draft")                         # cap -> translate -> END


# --------------------------------------------------------------------------- #
# iteration cap: MAX_ITERS=1 + always irrelevant -> exactly capped, terminates
# --------------------------------------------------------------------------- #


def test_iteration_cap_terminates_no_recursion_error(monkeypatch):
    """MAX_ITERS=1 + always-irrelevant -> exactly 1 rewrite, terminates at END, no RecursionError."""
    _setup_adaptive(monkeypatch, AGENTIC_RAG_MAX_ITERS="1")

    def _empty_retrieve(state):
        state.setdefault("timeline", []).append({
            "step": "rag_retrieval", "input_summary": "", "output": {"hits": 0},
            "latency_ms": 0.0, "degraded": True, "note": "fake-empty"})
        return {"rag_context": []}

    import src.v2.agentic.adaptive as adaptive_mod
    monkeypatch.setattr(adaptive_mod, "node_retrieve_v2", _empty_retrieve)

    state = _build_and_run()                          # would raise RecursionError if unbounded
    steps = _steps(state)
    assert steps.count("transform_query") == 1        # capped at exactly MAX_ITERS
    assert state.get("draft")                         # still reaches END (cap forces generate)


def test_worst_case_all_cycles_negative_terminates(monkeypatch):
    """All three cycles negative at once (relevance forced True so the budget goes to the answer cycle,
    hallucination always-False, answer always-False): still reaches END with no RecursionError.
    Also locks the derived-limit fix: MAX_ITERS=5 raised GraphRecursionError under the old fixed 50;
    with adaptive_recursion_limit() it terminates."""
    _setup_adaptive(monkeypatch)
    import src.v2.agentic.nodes as nodes_mod

    def _rel(state):
        state.setdefault("timeline", []).append(
            {"step": "grade_relevance", "input_summary": "", "output": {"documents_relevant": True},
             "latency_ms": 0.0, "degraded": False, "note": "forced relevant"})
        return {"documents_relevant": True}

    def _hall(state):
        state.setdefault("timeline", []).append(
            {"step": "hallucination_grade", "input_summary": "", "output": {"hallucination_grounded": False},
             "latency_ms": 0.0, "degraded": False, "note": "not grounded"})
        return {"hallucination_grounded": False}

    def _ans(state):
        state.setdefault("timeline", []).append(
            {"step": "answer_grade", "input_summary": "", "output": {"answer_useful": False},
             "latency_ms": 0.0, "degraded": False, "note": "not useful"})
        return {"answer_useful": False}

    monkeypatch.setattr(nodes_mod, "node_grade_documents_relevance", _rel)
    monkeypatch.setattr(nodes_mod, "node_hallucination_grade", _hall)
    monkeypatch.setattr(nodes_mod, "node_answer_grade", _ans)
    state = _build_and_run()                          # default MAX_ITERS=2, all cycles negative
    assert state.get("draft")                         # reaches END despite every cycle negative

    # MAX_ITERS=5 raised GraphRecursionError with the old fixed recursion_limit=50; derived limit fixes it
    _setup_adaptive(monkeypatch, AGENTIC_RAG_MAX_ITERS="5")
    monkeypatch.setattr(nodes_mod, "node_grade_documents_relevance", _rel)
    monkeypatch.setattr(nodes_mod, "node_hallucination_grade", _hall)
    monkeypatch.setattr(nodes_mod, "node_answer_grade", _ans)
    state5 = _build_and_run()
    assert state5.get("draft")                        # terminates at MAX_ITERS=5 too


# --------------------------------------------------------------------------- #
# no key -> web branch never appears; no real LLM invoked
# --------------------------------------------------------------------------- #


def test_no_key_no_web_branch(monkeypatch):
    """Without TAVILY_API_KEY the web branch never appears and route never selects web_search."""
    _setup_adaptive(monkeypatch)
    state = _build_and_run()
    steps = _steps(state)
    assert "web_search" not in steps
    assert state.get("route_decision") != "web_search"


def test_no_key_build_chat_model_returns_none(monkeypatch):
    """No key -> build_chat_model() is None, so graders use deterministic stubs (0 ChatOpenAI invokes)."""
    _setup_adaptive(monkeypatch)
    from src.v2.agentic.llm import build_chat_model
    assert build_chat_model() is None


# --------------------------------------------------------------------------- #
# off path: uses build_graph_v2 (grade_documents), NOT adaptive nodes
# --------------------------------------------------------------------------- #


def test_off_path_uses_current_v2_graph(monkeypatch):
    """AGENTIC_RAG=off -> run_email_v2 uses build_graph_v2 (grade_documents), no adaptive nodes."""
    for k in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    monkeypatch.setenv("V2_ENABLED", "1")
    monkeypatch.setenv("AGENTIC_RAG", "off")
    _reset()
    import src.v2 as v2
    try:
        state = v2.run_email_v2(JA_EMAIL, "off-1", thread_id="off-path")
        steps = _steps(state)
        assert "grade_documents" in steps            # current build_graph_v2 node
        assert "route_question" not in steps         # adaptive node absent
        assert "grade_relevance" not in steps
        assert state.get("draft")
    finally:
        v2.disengage_v2()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
