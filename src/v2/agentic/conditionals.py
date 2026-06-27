"""Adaptive cycle conditional routers (the 3 corrective loops).

INTENT (why these exist as separate routers):
    These are what turn the forward DAG into real AGENTIC cycles — each router decides whether to
    proceed or loop back, based on a grader verdict AND an iteration cap. The caps are the guarantee
    that the graph always reaches END (no RecursionError); the graph builder derives recursion_limit
    from MAX_ITERS (adaptive_recursion_limit) so this holds for any cap value, not just the default.

Cycle wiring (resolved in adaptive.py):
    cycle 1 (relevance): retrieve -> grade_relevance -> after_grade_relevance ->
        relevant => generate | irrelevant & grade_iters<MAX => transform_query -> retrieve
    cycle 2 (hallucination): generate -> hallucination_grade -> after_hallucination ->
        grounded => answer_grade | not & gen_iters<MAX => generate (regen)
    cycle 3 (answer): answer_grade -> after_answer ->
        useful => translate | not & grade_iters<MAX => transform_query -> retrieve

When the cap is hit we FORCE PROCEED (and the node writes a timeline note) rather than looping
forever — honest "bounded best-effort", not infinite retry.
"""
from __future__ import annotations

from .. import config


def _max_iters() -> int:
    try:
        config.reload()
        return int(config.AGENTIC_RAG_MAX_ITERS)
    except Exception:  # noqa: BLE001
        return 2


def after_route(state) -> str:
    """route_question -> retrieve | web_search | generate (by route_decision)."""
    decision = state.get("route_decision", "vector_search")
    if decision == "web_search":
        return "web_search"
    if decision == "direct_answer":
        return "generate"
    return "retrieve"


def after_grade_relevance(state) -> str:
    """Relevance cycle: relevant => generate; else rewrite+re-retrieve up to MAX_ITERS; cap => generate."""
    if state.get("documents_relevant", True):
        return "generate"
    if int(state.get("grade_iters", 0)) < _max_iters():
        return "transform_query"
    # cap reached and still not relevant -> proceed to generate (best-effort), do not loop forever
    state.setdefault("timeline", []).append({
        "step": "conditional_edge", "input_summary": "relevance_cap",
        "output": {"branch": "cap_reached_force_generate"},
        "latency_ms": 0.0, "degraded": False,
        "note": f"relevance not met after {_max_iters()} rewrites -> proceed to generate",
    })
    return "generate"


def after_hallucination(state) -> str:
    """Hallucination cycle: grounded => answer_grade; else regenerate up to MAX_ITERS; cap => answer_grade."""
    if state.get("hallucination_grounded", True):
        return "answer_grade"
    if int(state.get("gen_iters", 0)) < _max_iters():
        return "generate"
    state.setdefault("timeline", []).append({
        "step": "conditional_edge", "input_summary": "hallucination_cap",
        "output": {"branch": "cap_reached_force_answer_grade"},
        "latency_ms": 0.0, "degraded": False,
        "note": f"not grounded after {_max_iters()} regens -> proceed to answer_grade",
    })
    return "answer_grade"


def after_answer(state) -> str:
    """Answer cycle: useful => translate; else rewrite+re-retrieve up to MAX_ITERS; cap => translate."""
    if state.get("answer_useful", True):
        return "translate"
    if int(state.get("grade_iters", 0)) < _max_iters():
        return "transform_query"
    state.setdefault("timeline", []).append({
        "step": "conditional_edge", "input_summary": "answer_cap",
        "output": {"branch": "cap_reached_force_translate"},
        "latency_ms": 0.0, "degraded": False,
        "note": f"answer not useful after {_max_iters()} rewrites -> proceed to translate",
    })
    return "translate"
