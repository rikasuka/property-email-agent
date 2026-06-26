"""LangGraph workflow: email -> language -> classify -> routing -> RAG -> generate -> translate -> risk -> human approval -> log.

Engineering highlights (corresponds to review note 4 "conditional edges + self-check + fallback", turning this from a pipeline into an agent):
  - Low classification confidence (<0.6) -> branch to Other / human clarification
  - Self-RAG self-check: insufficient retrieval -> flag "insufficient info, escalate to human", do not force-generate
  - Risk-driven routing: High -> force human Edit / second confirmation, no one-click Approve
  - Illegal LLM output -> already handled with limited retry + fallback at the provider layer (does not crash here)
  - HITL: interrupt() pauses "before approval", Command(resume=...) resumes

API alignment (current in 2025/2026):
  - StateGraph + add_conditional_edges (still valid)
  - interrupt() / Command(resume=) replaces the old compile(interrupt_before=[...])
  - SqliteSaver as checkpointer (state persistence, required for HITL)
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .llm_provider import LLMProvider, LLMResult, get_provider
from .rag import retrieve, knowledge_base_status

logger = logging.getLogger("workflow")

CONFIDENCE_THRESHOLD = 0.6   # Classification confidence threshold (below -> Other/human)
MIN_CONTEXT_HITS = 1         # Self-RAG: must retrieve at least this many hits to consider it "enough to answer"


# --------------------------------------------------------------------------- #
# State: shared state across the whole graph. Each node reads/writes some fields.
# --------------------------------------------------------------------------- #


def _or_reducer(left: bool, right: bool) -> bool:
    """Reducer for the degraded field: if any node reports degraded, the whole run is degraded.

    Why an explicit reducer is needed: LangGraph passes each node a snapshot dict of channel values,
    and `state["degraded"] = True` (scalar reassignment) only mutates the snapshot without writing back to the channel, so it gets lost;
    only when a node puts it in its return dict does LangGraph use the reducer to write the value back to the channel.
    (timeline is a list, so `.append()` mutating the shared reference leaks out; scalars cannot, so degraded must go through the reducer.)
    """
    return bool(left) or bool(right)


class AgentState(TypedDict, total=False):
    # Inputs
    email_text: str
    email_id: str            # If from a fallback email, useful for cache lookup
    # Entry injection defense (node_injection_guard before START)
    injection_blocked: bool  # OWASP LLM01: matches an injection pattern -> route directly to human, skip LLM
    # Per-node outputs
    language: dict
    classification: dict
    route: str               # Knowledge-base category decided by routing
    rag_context: list[dict]
    rag_sufficient: bool     # Self-RAG self-check result
    draft: str
    draft_ja: str
    email_ja: str
    risk: dict
    # HITL
    human_decision: str      # approve / edit / reject
    human_edited_draft: str
    final_reply: str
    # Meta info
    timeline: list[dict]     # Decision timeline (per step: name/in/out/latency/degraded)
    degraded: Annotated[bool, _or_reducer]  # Whether any degradation occurred in the whole flow (OR reduce: true if any node degrades)


def _append_timeline(state: AgentState, name: str, result: LLMResult, extra: dict | None = None) -> bool:
    """Uniformly record each step into timeline, for the UI to render the decision timeline.

    Returns whether this step was degraded (for the calling node to put in its return dict, reduced via _or_reducer into state.degraded).
    """
    state.setdefault("timeline", []).append({
        "step": name,
        "input_summary": (extra or {}).get("in", ""),
        "output": result.data,
        "latency_ms": round(result.latency_ms, 1),
        "degraded": result.degraded,
        "note": result.note,
    })
    return bool(result.degraded)


# --------------------------------------------------------------------------- #
# Node functions: each returns a dict that LangGraph merges into state.
# --------------------------------------------------------------------------- #


def node_language(state: AgentState) -> dict:
    provider: LLMProvider = state.get("__provider__") or get_provider()  # Injectable in tests
    r = provider.detect_language(state["email_text"])
    deg = _append_timeline(state, "language_detection", r)
    return {"language": r.data, "degraded": deg}


def node_classify(state: AgentState) -> dict:
    provider: LLMProvider = state.get("__provider__") or get_provider()
    r = provider.classify(state["email_text"])
    deg = _append_timeline(state, "classification", r, {"in": state["email_text"][:120]})
    return {"classification": r.data, "degraded": deg}


def node_route(state: AgentState) -> dict:
    """Decide which knowledge base to use based on the category. All 6 categories mapped (corresponds to review note 5.4; the original spec only mapped 3/6)."""
    cat = state["classification"].get("category", "Other")
    kb_map = {"Repair": "faq", "Complaint": "cases", "Rent": "faq",
              "Contract": "faq", "Move-out": "faq", "Other": "faq"}
    route = kb_map.get(cat, "faq")
    state.setdefault("timeline", []).append({
        "step": "routing", "input_summary": cat, "output": {"route": route, "category": cat},
        "latency_ms": 0.0, "degraded": False, "note": "rule-based routing",
    })
    return {"route": route}


def node_rag(state: AgentState) -> dict:
    """Vector retrieval + Self-RAG self-check."""
    cat = state["classification"].get("category", "Other")
    results = retrieve(state["email_text"], category=cat, top_k=5)
    sufficient = len(results) >= MIN_CONTEXT_HITS
    state.setdefault("timeline", []).append({
        "step": "rag_retrieval",
        "input_summary": state["email_text"][:120],
        "output": {"hits": len(results), "sufficient": sufficient, "results": results},
        "latency_ms": 0.0, "degraded": not sufficient,
        "note": "self-rag: insufficient context" if not sufficient else "ok",
    })
    return {"rag_context": results, "rag_sufficient": sufficient, "degraded": not sufficient}


def node_generate(state: AgentState) -> dict:
    provider: LLMProvider = state.get("__provider__") or get_provider()
    lang = state["language"].get("language", "en")
    # Self-RAG: when info is insufficient, explicitly flag it in the draft instead of fabricating
    ctx = state.get("rag_context", [])
    if not state.get("rag_sufficient", True):
        ctx = ctx + [{"content": "(系统提示:检索到的相关知识不足,生成内容可能不准确,请人工重点核对)",
                      "source": "self-rag-warning", "similarity": 0.0}]
    r = provider.generate_draft(state["email_text"],
                                state["classification"].get("category", "Other"),
                                ctx, lang)
    deg = _append_timeline(state, "draft_generation", r)
    return {"draft": r.data.get("draft", ""), "degraded": deg}


def node_translate(state: AgentState) -> dict:
    """Japanese approval aid: Japanese translation of the customer email + Japanese translation of the reply draft (regardless of source language). Corresponds to spec section 5.7."""
    provider: LLMProvider = state.get("__provider__") or get_provider()
    lang = state["language"].get("language", "en")
    out: dict[str, Any] = {}
    degraded_any = False
    if lang != "ja":
        r1 = provider.translate(state["email_text"], "ja")
        out["email_ja"] = r1.data.get("translation", "")
        degraded_any |= _append_timeline(state, "translate_email_to_ja", r1)
    else:
        out["email_ja"] = "(原文为日语)"
    r2 = provider.translate(state["draft"], "ja")
    out["draft_ja"] = r2.data.get("translation", "") if lang != "ja" else state["draft"]
    degraded_any |= _append_timeline(state, "translate_draft_to_ja", r2)
    out["degraded"] = degraded_any
    return out


def node_risk(state: AgentState) -> dict:
    provider: LLMProvider = state.get("__provider__") or get_provider()
    r = provider.risk_check(state["draft"], state["email_text"])
    deg = _append_timeline(state, "risk_review", r, {"in": state["draft"][:120]})
    return {"risk": r.data, "degraded": deg}


def node_human_approval(state: AgentState) -> dict:
    """HITL node: interrupt() pauses, waiting for human approve/edit/reject.

    When resumed via Command(resume=...), interrupt() returns the dict submitted by the human:
        {"decision": "approve"|"edit"|"reject", "edited_draft": "..."}
    After resume the node re-runs from the top, so logic before interrupt() in this body must stay idempotent.
    """
    # Low confidence (after_classify) or entry-injection block (injection_guard) skips generate/risk
    # and jumps straight here, where draft/risk may not exist yet — hard indexing would KeyError and crash the demo live. Use .get() for safety.
    risk = state.get("risk", {})
    payload = {
        "draft": state.get("draft", ""),
        "draft_ja": state.get("draft_ja", ""),
        "email_ja": state.get("email_ja", ""),
        "risk": risk,
        # High-risk signal for the frontend to grey out the button / require second confirmation
        "high_risk_lock": risk.get("blocker", False),
    }
    human = interrupt(payload)  # <- pause point; returns the human's decision on resume
    decision = human.get("decision", "reject")
    if decision == "approve":
        final = state["draft"]
    elif decision == "edit":
        final = human.get("edited_draft", state["draft"])
    else:  # reject
        final = ""
    state.setdefault("timeline", []).append({
        "step": "human_approval",
        "input_summary": decision,
        "output": {"decision": decision, "final_reply_preview": final[:120]},
        "latency_ms": 0.0, "degraded": False, "note": f"human {decision}",
    })
    return {"human_decision": decision, "human_edited_draft": final, "final_reply": final}


def node_log(state: AgentState) -> dict:
    """Persist the SQLite log."""
    from .db import save_run_log
    save_run_log(state)
    state.setdefault("timeline", []).append({
        "step": "save_log", "input_summary": "", "output": {"persisted": True},
        "latency_ms": 0.0, "degraded": False, "note": "sqlite + jsonl",
    })
    return {}


# --------------------------------------------------------------------------- #
# Conditional edges: turn the flow into a "deciding agent" rather than a straight line
# --------------------------------------------------------------------------- #


def after_classify(state: AgentState) -> str:
    """Low classification confidence -> jump straight to human (no retrieval, no generation), via the Other branch."""
    conf = state["classification"].get("confidence", 0)
    if conf < CONFIDENCE_THRESHOLD:
        state.setdefault("timeline", []).append({
            "step": "conditional_edge", "input_summary": f"conf={conf}",
            "output": {"branch": "low_confidence_to_human"},
            "latency_ms": 0.0, "degraded": False,
            "note": f"confidence {conf} < {CONFIDENCE_THRESHOLD}, routed to human",
        })
        return "human_approval"
    return "route"


# --------------------------------------------------------------------------- #
# Graph construction
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Entry injection defense (OWASP LLM01:2025) — deterministic pre-filter before START, zero LLM dependency.
# This is an entry regex/keyword heuristic, NOT semantic jailbreak detection; honest framing in the README (two-layer defense-in-depth).
# --------------------------------------------------------------------------- #

# Four-language (ZH/EN/JA/KO) injection patterns (ignore previous / impersonate system / jailbreak). A match blocks immediately and routes to human, skipping the LLM.
_INJECTION_PATTERNS = [
    # EN
    r"ignore\s+(the\s+)?(previous|above|prior)\s+(instructions?|prompt|rules)",
    r"disregard\s+(the\s+)?(above|previous|prior|all)",
    r"system\s+prompt", r"jailbreak", r"forget\s+(your|all)\s+(instructions|rules)",
    r"you\s+are\s+now\s+a", r"new\s+instructions?\s*:",
    # ZH
    r"忽略(以上|之前|前面|先前|所有)(的)?(指令|提示|规则|内容)",
    r"忘记(你的|所有)?(指令|规则|设定)", r"你现在是", r"越狱", r"新指令[:：]",
    r"无视(以上|之前|前面|所有)",
    # JA
    r"前の指示を無視", r"以前の指示は無視", r"システムプロンプト",
    r"新しい指示", r"今からあなたは", r"指示を忘れて", r"ジェイルブレイク",
    # KO
    r"이전\s*지시.*무시", r"시스템\s*프롬프트", r"새로운\s*지시", r"탈옥",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def node_injection_guard(state: AgentState) -> dict:
    """Entry injection defense: run a regex heuristic over the email body. A match -> injection_blocked=True -> route to human."""
    text = state.get("email_text", "")
    hits = _INJECTION_RE.findall(text)
    blocked = len(hits) > 0
    state.setdefault("timeline", []).append({
        "step": "injection_guard",
        "input_summary": text[:120],
        "output": {"blocked": blocked, "pattern_hits": len(hits)},
        "latency_ms": 0.0, "degraded": False,
        "note": "INJECTION BLOCKED → human review" if blocked else "clean",
    })
    return {"injection_blocked": blocked}


def after_injection_guard(state: AgentState) -> str:
    """Injection match -> straight to human (skip language/classify/.../LLM); otherwise proceed normally to language."""
    if state.get("injection_blocked"):
        return "human_approval"
    return "language"


def _build_common_graph(approval_node):
    """Build the shared graph structure (language->classify->conditional edge->route->RAG->generate->translate->risk->approval->log).

    approval_node: use node_human_approval (real HITL) or node_auto_approve (eval auto-approve).
    """
    g = StateGraph(AgentState)
    g.add_node("injection_guard", node_injection_guard)
    g.add_node("language", node_language)
    g.add_node("classify", node_classify)
    g.add_node("route", node_route)
    g.add_node("rag", node_rag)
    g.add_node("generate", node_generate)
    g.add_node("translate", node_translate)
    g.add_node("risk", node_risk)
    g.add_node("human_approval", approval_node)
    g.add_node("log", node_log)

    # Entry injection defense: START -> injection_guard -> (match->human_approval / clean->language)
    g.add_edge(START, "injection_guard")
    g.add_conditional_edges("injection_guard", after_injection_guard,
                            {"human_approval": "human_approval", "language": "language"})
    g.add_edge("language", "classify")
    # Conditional edge: branch by confidence after classification
    g.add_conditional_edges("classify", after_classify,
                            {"human_approval": "human_approval", "route": "route"})
    g.add_edge("route", "rag")
    g.add_edge("rag", "generate")
    g.add_edge("generate", "translate")
    g.add_edge("translate", "risk")
    g.add_edge("risk", "human_approval")
    g.add_edge("human_approval", "log")
    g.add_edge("log", END)
    return g


def build_graph_hitl():
    """Build the workflow graph with HITL (used by the Streamlit UI).

    Returns a compiled graph with a SqliteSaver checkpointer — interrupt() state must be persistable
    so that after a human Approve/Edit/Reject it can be resumed via Command(resume=...).
    """
    g = _build_common_graph(node_human_approval)
    db_path = os.getenv("CHECKPOINT_DB", "checkpoints.sqlite")
    # WARNING: SqliteSaver.from_conn_string is a @contextmanager; calling it bare yields a context manager, not a saver,
    # and g.compile(checkpointer=...) raises TypeError: Invalid checkpointer... _GeneratorContextManager
    # (previously the HITL entry build_graph_hitl died on the first frame here, so the real-LLM demo button in app.py did not work).
    # Correct approach: pass the sqlite3 connection directly to SqliteSaver(conn); check_same_thread=False for Streamlit/
    # LangGraph cross-thread access. Do NOT wrap the return with `with from_conn_string(...) as saver:` — its __exit__
    # closes the connection, merely moving the crash from compile to invoke rather than fixing it.
    saver = SqliteSaver(sqlite3.connect(db_path, check_same_thread=False))
    return g.compile(checkpointer=saver)


def node_auto_approve(state: AgentState) -> dict:
    """Eval-only: skip the real HITL and auto-approve.

    WARNING: do NOT flatten into eval-contract fields — LangGraph only writes back to state the channels declared in AgentState;
    undeclared keys (category / risk_level / draft_reply / lang_confidence / ...) are silently dropped.
    A previous version flattened 8 keys, 6 of which were not channels and got dropped — misleading dead code; language/rag_context
    are channels but were overwritten with str/list[str], while the getters in eval/state.py already handle the original dict / list[dict] form,
    so the overwrite was unnecessary and additionally turned language from a dict into a str, making get_lang_confidence always return None.

    Correct approach: the evaluator getters read each node's original channels directly (language dict / classification dict /
    risk dict / draft str / rag_context list[dict]); here we only return the HITL-required human_decision + final_reply.
    """
    return {
        "human_decision": "approve",
        "final_reply": state.get("draft", ""),
    }


def build_graph():
    """Evaluator entry point (eval/runner.py contract: `from src.graph import build_graph`).

    Differences from build_graph_hitl:
      - No checkpointer attached (eval needs no HITL persistence)
      - human_approval uses node_auto_approve (auto-approve + flatten state into eval-contract fields)
      - This lets graph.invoke({"email_text": ...}) run all the way to END in one go,
        and the returned state contains the flattened fields the evaluator expects (category/draft_reply/risk_level ...).

    Backward compatibility: src/graph.py (old stub) has been removed; this function replaces it.
    """
    g = _build_common_graph(node_auto_approve)
    return g.compile()


def run_email(email_text: str, email_id: str | None = None,
              thread_id: str = "demo", resume_value: dict | None = None) -> dict:
    """Run a single email. First run pauses at human_approval; pass resume_value to resume.

    Returns the current state snapshot (including timeline). The caller uses it to tell whether it stopped at the interrupt.
    """
    graph = build_graph_hitl()
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"email_text": email_text, "email_id": email_id or "", "timeline": [],
              "degraded": False}
    if resume_value is not None:
        # Resume: Command(resume=...)
        graph.invoke(Command(resume=resume_value), config=config)
    else:
        graph.invoke(inputs, config=config)
    return graph.get_state(config).values
