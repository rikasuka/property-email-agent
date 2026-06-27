"""Adaptive Agentic RAG graph builder (overrides EVOLUTION_v2.md §A6).

INTENT (why a third builder alongside build_graph_v2):
    LangGraph graphs are immutable once compiled and edges cannot be overridden, and v1 is frozen.
    So — exactly like build_graph_v2 did for the A6 grade — we COMPOSE a fresh graph reusing v1 node
    atoms, replacing only the route->rag->grade->generate segment with the adaptive segment
    (route_question -> retrieve -> grade relevance -> {generate | rewrite+re-retrieve};
    generate -> hallucination_grade -> {answer_grade | regen}; answer_grade -> {translate | rewrite}).
    This is the LangGraph official adaptive-RAG reference topology, adapted to reuse our retrieve_v2
    single source of truth and our v1 generate (for middleware governance).

What is reused unchanged from v1 (frozen): injection_guard, language, classify, risk, human_approval,
log, after_injection_guard, after_classify. Only after_classify's "route" target is remapped to
route_question. EXCEPTION — translate: the adaptive graph wires node_translate_v2 (DeepSeek-robust;
fixes v1 BUG#3 from the v2 side) instead of v1 node_translate; see nodes.py section 9. The current
build_graph_v2 is NOT modified (off-path stays bit-for-bit, including its v1 translate).

recursion_limit: the 3 cycles can run more steps than v1's linear pipeline. Rather than a fixed
constant, the limit is DERIVED from AGENTIC_RAG_MAX_ITERS via adaptive_recursion_limit() so the
"always reaches END, no RecursionError" guarantee holds for ANY cap value (a fixed 50 would raise
GraphRecursionError at MAX_ITERS>=5). Worst-case node visits scale ~9 per MAX_ITERS (when relevance
is always-true and hallucination/answer are always-false, every cycle is driven to its cap); the
formula 12*M+30 gives comfortable headroom, floored at 50. The per-cycle iteration caps in
conditionals.py are the primary termination guarantee; this derived limit is the matching headroom.
"""
from __future__ import annotations

import os
import sqlite3

from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver

# node_human_approval is intentionally NOT imported: the adaptive HITL builder always wires the
# .get()-safe node_human_approval_v2 instead (see build_graph_v2_adaptive_hitl docstring for why).
from ...workflow import (after_classify, after_injection_guard, node_auto_approve,
                          node_classify, node_injection_guard, node_language,
                          node_log, node_risk)
from .. import config
from ..nodes.grade import V2AgentState
from ..nodes.hitl_secure import node_human_approval_v2
from . import nodes
from .conditionals import (after_answer, after_grade_relevance, after_hallucination,
                            after_route)
from .retriever import node_retrieve_v2

# recursion_limit is derived from AGENTIC_RAG_MAX_ITERS (see adaptive_recursion_limit) so the
# no-RecursionError guarantee holds for any cap. A fixed 50 would raise at MAX_ITERS>=5.
def adaptive_recursion_limit() -> int:
    """recursion_limit scaled to MAX_ITERS: max(50, 12*MAX_ITERS + 30). Guarantees END for any cap."""
    try:
        m = _max_iters_public()
    except Exception:  # noqa: BLE001
        m = 2
    return max(50, m * 12 + 30)


def _max_iters_public() -> int:
    # local import to avoid a cycle (conditionals imports nothing from adaptive, but keep it lazy)
    from .conditionals import _max_iters
    return _max_iters()


def _after_classify_adaptive(state) -> str:
    """v1 after_classify returns 'route' or 'human_approval'; remap 'route' -> 'route_question'."""
    decision = after_classify(state)
    return "route_question" if decision == "route" else decision


def _build_adaptive_common(approval_node):
    """Adaptive topology: v1 atoms up to classify, then the adaptive segment, then v1 translate..log."""
    config.reload()
    halluc_check = bool(config.AGENTIC_RAG_HALLUCINATION_CHECK)

    g = StateGraph(V2AgentState)
    # ── v1 atoms (frozen, reused) ──
    g.add_node("injection_guard", node_injection_guard)
    g.add_node("language", node_language)
    g.add_node("classify", node_classify)
    # ── adaptive segment nodes ──
    g.add_node("route_question", nodes.node_route_question)
    g.add_node("retrieve", node_retrieve_v2)
    g.add_node("web_search", nodes.node_web_search)
    g.add_node("grade_relevance", nodes.node_grade_documents_relevance)
    g.add_node("transform_query", nodes.node_transform_query)
    g.add_node("generate", nodes.node_generate_v2)
    g.add_node("hallucination_grade", nodes.node_hallucination_grade)
    g.add_node("answer_grade", nodes.node_answer_grade)
    # ── v1 atoms tail (frozen, reused) ──
    g.add_node("translate", nodes.node_translate_v2)   # v2 DeepSeek-robust translate (BUG#3 fix); v1 frozen
    g.add_node("risk", node_risk)
    g.add_node("human_approval", approval_node)
    g.add_node("log", node_log)

    # ── wiring: head (identical to v1 up to classify) ──
    g.add_edge(START, "injection_guard")
    g.add_conditional_edges("injection_guard", after_injection_guard,
                            {"human_approval": "human_approval", "language": "language"})
    g.add_edge("language", "classify")
    # classify -> route_question (remapped) | human_approval
    g.add_conditional_edges("classify", _after_classify_adaptive,
                            {"route_question": "route_question", "human_approval": "human_approval"})

    # ── adaptive segment: route_question branches by source ──
    g.add_conditional_edges("route_question", after_route,
                            {"retrieve": "retrieve", "web_search": "web_search", "generate": "generate"})

    # ── cycle 1 (relevance): retrieve -> grade_relevance -> {generate | transform_query -> retrieve} ──
    g.add_edge("retrieve", "grade_relevance")
    g.add_conditional_edges("grade_relevance", after_grade_relevance,
                            {"generate": "generate", "transform_query": "transform_query"})
    g.add_edge("transform_query", "retrieve")          # corrective re-retrieve loop
    # web branch bypasses the relevance cycle -> straight to generate
    g.add_edge("web_search", "generate")

    # ── cycle 2 (hallucination) + cycle 3 (answer), only when HALLUCINATION_CHECK=on ──
    if halluc_check:
        g.add_edge("generate", "hallucination_grade")
        g.add_conditional_edges("hallucination_grade", after_hallucination,
                                {"answer_grade": "answer_grade", "generate": "generate"})
        g.add_conditional_edges("answer_grade", after_answer,
                                {"translate": "translate", "transform_query": "transform_query"})
    else:
        # adaptive-light: skip both graders, straight from generate to translate
        g.add_edge("generate", "translate")

    # ── tail (identical to v1) ──
    g.add_edge("translate", "risk")
    g.add_edge("risk", "human_approval")
    g.add_edge("human_approval", "log")
    g.add_edge("log", END)
    return g


def build_graph_v2_adaptive(approval_node=node_auto_approve):
    """Evaluation entry for the adaptive graph: auto-approve, no checkpointer.

    Invoke with config={"recursion_limit": adaptive_recursion_limit()} (callers do this).
    """
    return _build_adaptive_common(approval_node).compile()


def build_graph_v2_adaptive_hitl():
    """UI entry for the adaptive graph: real HITL + SqliteSaver (mirrors build_graph_v2_hitl).

    ALWAYS wires node_human_approval_v2 -- never v1 node_human_approval. Reason: v1's node hard-indexes
    state["draft"] on the resume path (src/workflow.py:203,205). On short-circuit-to-human_approval
    paths -- injection-blocked via after_injection_guard, or low-confidence via after_classify -- the
    graph skips `generate`, so the state has no `draft` channel, and resuming with decision="approve"
    raises KeyError and crashes the demo live. node_human_approval_v2 reads draft via .get (returns ""
    when absent), so those paths degrade gracefully (empty reply / still-editable) instead of crashing.
    The token gate is orthogonal and stays internal to the v2 node, driven by HITL_TOKEN_CHECK (off ->
    no check = the same demo behavior), so this changes nothing about the off-check flow.

    Scope note: the frozen off-path build_graph_v2_hitl (src/v2/graph.py) still selects v1 node under
    HITL_TOKEN_CHECK=off and therefore retains this pre-existing crash; it is out of scope here (graph.py
    is frozen, and the UI exercises the adaptive path via UI_GRAPH=v2 + AGENTIC_RAG=adaptive). Wiring v2
    here closes the hole for the live demo without touching any frozen file.
    """
    config.reload()
    approval_node = node_human_approval_v2
    g = _build_adaptive_common(approval_node)
    db_path = os.getenv("CHECKPOINT_DB", "checkpoints.sqlite")
    saver = SqliteSaver(sqlite3.connect(db_path, check_same_thread=False))
    return g.compile(checkpointer=saver)
