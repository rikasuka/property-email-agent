"""A6 graph composition: build_graph_v2 rebuilds the topology, reusing all v1 node atoms.

Why [rebuild] instead of [modify v1]: LangGraph graphs are immutable once compiled and
outgoing edges cannot be overridden (add_edge("rag","generate") is hardcoded in v1), so
v1's build_graph cannot be modified (and modifying v1 is forbidden). The correct approach
is option (c) — compose and rebuild: import v1's 10 node_* + 2 after_* as atoms, only add
node_grade_documents, and replace v1's `rag→generate` with
`rag→grade_documents→(sufficient→generate | insufficient→human_approval)`.
Zero node-logic duplication (only ~20 lines of wiring are repeated).

v1's build_graph / build_graph_hitl are left untouched; the v1 baseline still uses them.
build_graph_v2 is [a separate graph], used only when UI_GRAPH=v2 / eval pass^k which=v2.
When GRADE_MODE=disabled, grade always routes to generate, behaving like v1 (with only one
extra lightweight noop node).

Honest boundary: grade is rule-based scoring (zero LLM), not a true CRAG LLM relevance
grader — that is a deliberate A6 tradeoff (avoiding LLM cost/non-determinism on a
high-frequency node); rule-based scoring is sufficient to trigger human escalation on
empty/weak retrieval.
"""
from __future__ import annotations

import os
import sqlite3

from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver

from ..workflow import (after_classify, after_injection_guard,
                         node_auto_approve, node_classify, node_generate,
                         node_human_approval, node_injection_guard, node_language,
                         node_log, node_rag, node_risk, node_route, node_translate)
from . import config
from .nodes.grade import V2AgentState, after_grade, node_grade_documents
from .nodes.hitl_secure import node_human_approval_v2


def _build_v2_common(approval_node):
    """v2 topology: isomorphic to v1's _build_common_graph, but rag→grade_documents→conditional edge→(generate|human)."""
    g = StateGraph(V2AgentState)
    # 10 v1 node atoms + 1 new grade node
    g.add_node("injection_guard", node_injection_guard)
    g.add_node("language", node_language)
    g.add_node("classify", node_classify)
    g.add_node("route", node_route)
    g.add_node("rag", node_rag)
    g.add_node("grade_documents", node_grade_documents)   # ← v2 new
    g.add_node("generate", node_generate)
    g.add_node("translate", node_translate)
    g.add_node("risk", node_risk)
    g.add_node("human_approval", approval_node)
    g.add_node("log", node_log)

    # Wiring: identical to v1 up to rag
    g.add_edge(START, "injection_guard")
    g.add_conditional_edges("injection_guard", after_injection_guard,
                            {"human_approval": "human_approval", "language": "language"})
    g.add_edge("language", "classify")
    g.add_conditional_edges("classify", after_classify,
                            {"human_approval": "human_approval", "route": "route"})
    g.add_edge("route", "rag")
    # ← v2 change: v1 is add_edge("rag","generate"); here we insert grade
    g.add_edge("rag", "grade_documents")
    g.add_conditional_edges("grade_documents", after_grade,
                            {"generate": "generate", "human_approval": "human_approval"})
    g.add_edge("generate", "translate")
    g.add_edge("translate", "risk")
    g.add_edge("risk", "human_approval")
    g.add_edge("human_approval", "log")
    g.add_edge("log", END)
    return g


def build_graph_v2():
    """Evaluation entry: human_approval uses node_auto_approve (auto-pass), no checkpointer attached.

    Corresponds to v1's build_graph; when GRADE_MODE=disabled, behavior equals v1 (grade always routes to generate).
    """
    return _build_v2_common(node_auto_approve).compile()


def build_graph_v2_hitl():
    """UI entry: human_approval uses node_human_approval (real HITL), with SqliteSaver attached.

    Corresponds to v1's build_graph_hitl (interrupt/Command(resume) persistence).
    A9: HITL_TOKEN_CHECK=on → wrapped as node_human_approval_v2 (server-side strict token
    validation, forced server_reject on wrong token); off → v1 node_human_approval (= v1 demo behavior).
    """
    config.reload()
    approval_node = node_human_approval_v2 if config.HITL_TOKEN_CHECK else node_human_approval
    g = _build_v2_common(approval_node)
    db_path = os.getenv("CHECKPOINT_DB", "checkpoints.sqlite")
    saver = SqliteSaver(sqlite3.connect(db_path, check_same_thread=False))
    return g.compile(checkpointer=saver)
