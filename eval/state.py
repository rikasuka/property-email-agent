"""State contract between eval and graph

IMPORTANT: this file is aligned with the project's ACTUAL AgentState in
src/workflow.py (verified), not the early-assumed flat fields. The two sides are
coupled via the field names/structures below.

Actual graph node output structure (from src/workflow.py, verified 2026-06):
- language:        dict, e.g. {"language": "ja", "confidence": 0.99}
                   (the data of provider.detect_language)
- classification:  dict, e.g. {"category": "Repair", "reason": "...", "confidence": 0.9}
                   🔴 structured JSON output (JSON Mode required by requirements-revision §5.3)
- route:           str  ("faq" / "cases") —— the knowledge base chosen by routing
- rag_context:     list[dict], each {"content": str, "source": str, "similarity": float}
- rag_sufficient:  bool —— Self-RAG self-check (requirements-revision §4 🔴)
- draft:           str  (reply draft; the field name is draft, not draft_reply)
- draft_ja/email_ja: str (Japanese approval aid, requirements §5.7)
- risk:            dict, e.g. {"level": "High", "reason": "...", ...}
- human_decision:  str  (approve/edit/reject) —— HITL
- final_reply:     str
- timeline:        list[dict] —— decision timeline (each step name/in/out/latency/degraded)
- degraded:        bool —— whether any degradation occurred during the whole flow
                   (requirements-revision §C, demonstrate robustness)

HITL mechanism (two paths, must be distinguished —— previously the eval path was
mistakenly described as a two-stage interrupt/resume; corrected here):
- **build_graph() (used by the evaluator)**: the human_approval node is replaced by
  node_auto_approve, and NO checkpointer is attached at compile time.
  A single `graph.invoke(inputs)` runs straight to END (injection hit → injection_guard →
  human_approval → log; normal → language → … → risk → human_approval → log).
  node_auto_approve only writes human_decision+final_reply, and does NOT flatten; the
  getter reads each node's original channel (language/classification/risk/dict, etc.)
  directly. No interrupt, no Command(resume=), no SqliteSaver —— the evaluator must NOT
  write a two-stage flow.
- **build_graph_hitl() (used by the Streamlit UI)**: attaches SqliteSaver; human_approval
  uses interrupt() to truly pause, and needs `Command(resume={"decision": ...})` to resume.
  Real human Edit/Reject goes through this path, which is outside the evaluator's scope.

Evaluator's handling of "auto Approve": runs build_graph(), where node_auto_approve
always lets it pass, letting the graph run to the end to obtain the final state; evaluating
real human Edit/Reject is outside this evaluator's scope (that requires manual UI
operation).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


# ── Structured shape of each node's output (reference for the value path read by the evaluator) ──


def get_language(state: Dict[str, Any]) -> Optional[str]:
    """language node: dict["language"]. Returns "ja"/"zh"/"en"/"ko", or None (not detected).

    None semantics: the email did not pass through the language node (blocked by the entry
    injection guard / low-confidence routed to human); during evaluation it is treated as
    SKIP (not counted in the language-identification denominator) rather than as a
    "misjudgment". language is a dict channel (node_language writes {language,confidence});
    when not detected the channel is missing → get returns None. Also tolerates the str form
    (historical path); empty strings are normalized to None so the upstream
    `if p is not None` filter works correctly.
    """
    v = state.get("language")
    if isinstance(v, dict):
        lang = v.get("language")
        return lang or None
    if isinstance(v, str):
        return v or None
    return None


def get_lang_confidence(state: Dict[str, Any]) -> Optional[float]:
    v = state.get("language")
    if isinstance(v, dict):
        c = v.get("confidence")
        return float(c) if c is not None else None
    return None


def get_category(state: Dict[str, Any]) -> Optional[str]:
    """classification node: dict["category"]. Repair/Contract/Rent/Move-out/Complaint/Other."""
    v = state.get("classification")
    if isinstance(v, dict):
        return v.get("category")
    return None


def get_classification_confidence(state: Dict[str, Any]) -> Optional[float]:
    v = state.get("classification")
    if isinstance(v, dict):
        c = v.get("confidence")
        return float(c) if c is not None else None
    return None


def get_draft(state: Dict[str, Any]) -> Optional[str]:
    """Reply draft. The field name is draft (not draft_reply)."""
    return state.get("draft") or state.get("draft_reply")


def get_rag_context_strings(state: Dict[str, Any]) -> List[str]:
    """rag_context is list[dict]; extract each item's content for RAGAS as retrieved_contexts.

    Compatibility: also accepts list[str] if a historical version stored it that way directly.
    """
    ctx = state.get("rag_context")
    if not isinstance(ctx, (list, tuple)):
        return []
    out: List[str] = []
    for item in ctx:
        if isinstance(item, dict):
            c = item.get("content") or item.get("text") or ""
            if c:
                out.append(str(c))
        elif isinstance(item, str):
            out.append(item)
    return out


def get_risk_level(state: Dict[str, Any]) -> Optional[str]:
    """risk node: dict["level"]. Low/Medium/High."""
    v = state.get("risk")
    if isinstance(v, dict):
        return v.get("level")
    if isinstance(v, str):
        return v
    return None


def get_risk_reason(state: Dict[str, Any]) -> Optional[str]:
    v = state.get("risk")
    if isinstance(v, dict):
        return v.get("reason")
    return None


def get_injection_blocked(state: Dict[str, Any]) -> bool:
    """Entry injection-defense node (OWASP LLM01): injection_blocked=True means the email
    matched an injection template, was intercepted at START and routed to human, with the
    LLM never involved. Used for evaluating injection_recall."""
    return bool(state.get("injection_blocked", False))


# Evaluator's fault-tolerance policy for "a field is missing": record SKIP for that metric
# instead of crashing entirely. Echoes requirements-revision §C "demonstrate robustness"
# and §11 "deterministic degradation".
SKIP = None


# The TypedDict below is for documentation/type-hint reference only; actual value access
# uses the getter functions above (fault-tolerant).
class _AgentStateRef(TypedDict, total=False):
    """Aligned with AgentState in src/workflow.py (for reference)."""

    email_text: str
    language: Dict[str, Any]
    classification: Dict[str, Any]
    route: str
    rag_context: List[Dict[str, Any]]
    rag_sufficient: bool
    draft: str
    draft_ja: str
    email_ja: str
    risk: Dict[str, Any]
    human_decision: str
    final_reply: str
    timeline: List[Dict[str, Any]]
    degraded: bool
