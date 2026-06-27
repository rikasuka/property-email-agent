"""A6 CRAG grade→HITL: retrieval-quality scoring + insufficient escalation to human.

Targets the v1 pain point: node_rag computed rag_sufficient but did NOT route — the flag was set
and forgotten, so generation still ran on insufficient retrieval (the LLM hallucinates easily on
empty/weak context). A6 turns "retrieval quality" into a routing decision:
score < GRADE_INSUFFICIENT_THRESHOLD → human_approval (CRAG "correction": when not confident, do
not auto-answer, hand off to human); otherwise → generate. When GRADE_MODE=disabled it always
goes to generate (= v1 behavior).

Scoring rule (zero LLM, deliberately avoiding a real LLM — grade is a high-frequency node, and
adding an LLM brings heavy cost/latency/non-determinism):
  score = 0.6 * best_similarity (relevance of the single strongest evidence) + 0.4 * coverage
  (fraction of query tokens covered by retrieved docs)
  Empty rag_context → score=0 (insufficient).
best_sim reuses the similarity already computed by node_rag (cosine/max-fusion normalized score);
coverage uses v1 _tokenize (single tokenization source).
A result is insufficient only when BOTH dimensions are low — this prevents both "a single weak hit
being misjudged as sufficient" and "multiple irrelevant hits padding the score".

LangGraph persists only declared channels; grade_score/grade_sufficient are not in v1 AgentState,
so the graph must be built with V2AgentState (extends v1 + adds two channels), otherwise the values
returned by the node are silently dropped and after_grade cannot read them.
"""
from __future__ import annotations

from typing import Any, TypedDict

from ...rag import _tokenize
from ...workflow import AgentState


class V2AgentState(AgentState, total=False):
    """v2 state: inherits all channels of v1 AgentState (including degraded as
    Annotated[bool,_or_reducer]), and adds grade channels + __provider__ (the v2 middleware
    injection point; declaring it explicitly is safer).

    Adaptive Agentic RAG channels (added by the AGENTIC_RAG=adaptive upgrade; LangGraph persists
    ONLY declared channels, so every value a cycle node returns must be declared here or it is
    silently dropped). These are pure additions: when AGENTIC_RAG=off the current build_graph_v2
    graph never writes them, so they are inert.
    """

    grade_score: float
    grade_sufficient: bool
    __provider__: Any
    # ── Adaptive Agentic RAG channels (override EVOLUTION_v2.md §A6) ──
    retrieval_query: str        # the (possibly rewritten) query used for the current retrieve cycle
    route_decision: str         # node_route_question verdict: vector_search | web_search | direct_answer
    grade_iters: int            # relevance-cycle iteration counter (caps the retrieve<->rewrite loop)
    gen_iters: int              # hallucination/regen-cycle iteration counter (caps the generate<->regrade loop)
    documents_relevant: bool    # node_grade_documents_relevance verdict (all docs relevant?)
    hallucination_grounded: bool  # node_hallucination_grade verdict (draft grounded in retrieved docs?)
    answer_useful: bool         # node_answer_grade verdict (draft actually addresses the question?)
    web_context: list           # web_search results, same shape as rag_context, merged into generate


def _threshold() -> float:
    from .. import config
    try:
        config.reload()
        return float(config.GRADE_INSUFFICIENT_THRESHOLD)
    except Exception:                      # noqa: BLE001
        return 0.35


def _coverage(query: str, docs: list[dict]) -> float:
    """Fraction of query tokens covered by the retrieved docs (0-1). Zero LLM, reuses v1 _tokenize
    (single tokenization source)."""
    if not query or not docs:
        return 0.0
    qtoks = set(_tokenize(query))
    if not qtoks:
        return 0.0
    corpus = " ".join(str(d.get("content", "")) for d in docs).lower()
    hit = sum(1 for t in qtoks if t in corpus)
    return round(hit / len(qtoks), 3)


def node_grade_documents(state: V2AgentState) -> dict:
    """Score the retrieval result of node_rag. Writes grade_score/grade_sufficient (V2AgentState
    channels)."""
    docs = state.get("rag_context", []) or []
    if not docs:
        score = 0.0
    else:
        best_sim = max((float(d.get("similarity", 0.0)) for d in docs), default=0.0)
        cov = _coverage(state.get("email_text", ""), docs)
        score = round(0.6 * best_sim + 0.4 * cov, 3)
    sufficient = score >= _threshold()
    state.setdefault("timeline", []).append({
        "step": "grade_documents",
        "input_summary": f"n_docs={len(docs)}",
        "output": {"grade_score": score, "grade_sufficient": sufficient},
        "latency_ms": 0.0, "degraded": False,
        "note": "sufficient→generate" if sufficient else "INSUFFICIENT→human_approval",
    })
    return {"grade_score": score, "grade_sufficient": sufficient}


def after_grade(state: V2AgentState) -> str:
    """Single conditional edge: GRADE_MODE=disabled → always generate (= v1); enabled → escalate
    insufficient results to human."""
    from .. import config
    config.reload()
    if str(config.GRADE_MODE).lower() == "disabled":
        return "generate"
    # enabled: when grade_sufficient is absent, default to True (don't block; avoid unexpectedly
    # escalating to human due to a missing field)
    if state.get("grade_sufficient", True):
        return "generate"
    return "human_approval"
