"""v2 config center: read all v2 switches in one place, all default off = v1 behavior.

Design intent (maps to "don't modify v1 + decouple"):
    every v2 capability is toggled via an env var. Not explicitly enabled means
    v1 behavior — so the v1 baseline always runs, and any v2 failure falls back to V2_ENABLED=0.

    Config is SCHEMA-driven: on import each switch is read into a module-level
    constant (ergonomics: other modules just `from .config import PII_MASK`),
    and reload() re-reads everything after a test mutates env vars.
"""
from __future__ import annotations

import os

# (name, kind, default)  kind ∈ flag|str|float|int
# flag -> bool(1/true/yes/on); str/float/int parsed literally, str is lowercased+stripped
_SCHEMA: list[tuple[str, str, str]] = [
    # ── master switch ──
    ("V2_ENABLED", "flag", "0"),
    # ── A4 observability ──
    ("LANGFUSE_ENABLED", "flag", "0"),
    ("LANGFUSE_HOST", "str", "http://localhost:3000"),
    ("LANGFUSE_PUBLIC_KEY", "str", ""),
    ("LANGFUSE_SECRET_KEY", "str", ""),
    # ── A5 PII masking (off/regex/presidio/llm) ──
    ("PII_MASK", "str", "off"),
    # ── A8 Spotlighting + Prompt Guard(off/regex/promptguard2)──
    ("SPOTLIGHTING_ENABLED", "flag", "0"),
    ("PROMPT_GUARD", "str", "off"),
    # ── A1/A11 RAG components ──
    ("RAG_EMBEDDING", "str", "v1"),        # v1 / bge_m3 / api
    # Default rrf. A/B (eval/v2/rag_ab, 12 multilingual queries, re-run after fixing the _v2_fn env-
    # pollution bug that had made the prior report claim a false "tie") measured:
    #   v2_max_norm(off)=0.6183  v2_max_norm_bge=0.6533
    #   v2_rrf(off)=0.9276       v2_rrf_bge=0.9671   <- winner
    # rrf beats max_norm by a wide margin (the prior "max_norm==rrf tie, keep max_norm" comment was
    # wrong — it relied on the bug-poisoned report). The real cross-lingual gain comes from rrf fusion
    # + the BGE multilingual reranker together: rrf+bge lifts en 0.594→0.959 and ko 0.0→1.0 vs v1.
    # Default rrf+bge = the measured optimum; RAG_FUSION=max_norm is retained as an opt-in for ablation.
    ("RAG_FUSION", "str", "rrf"),          # rrf (default, measured best) / max_norm
    # Default bge (multilingual cross-encoder, driven via sentence-transformers CrossEncoder). A/B
    # measured via eval/v2/rag_ab.py; on a machine without the BGE model / network, BGEReranker.available
    # is False and get_reranker() degrades to PassthroughReranker, so retrieve_v2 stays equivalent to
    # no rerank (graceful opt-out, no crash). Override with RAG_RERANKER=off to force passthrough.
    ("RAG_RERANKER", "str", "bge"),        # bge (default) / v1 / off
    ("RAG_AB_MODE", "flag", "0"),
    # ── A6 CRAG grade ──
    ("GRADE_MODE", "str", "disabled"),     # disabled / enabled
    ("GRADE_INSUFFICIENT_THRESHOLD", "float", "0.35"),
    # ── Adaptive Agentic RAG (overrides EVOLUTION_v2.md §A6) ──
    # INTENT (why these switches exist): EVOLUTION_v2.md §A6 deliberately cut the corrective
    # query-rewrite -> re-retrieve loop (reason: marginal gain on a 12-doc flat FAQ + an extra LLM
    # call risking Windows timeouts). This upgrade OVERRIDES that decision to ship a full Adaptive
    # RAG (LangGraph official adaptive-RAG reference topology: route_question + relevance grade +
    # query rewrite/re-retrieve cycle + hallucination grade + answer grade + optional web search).
    # DEFAULT = off so the current build_graph_v2 path stays BIT-FOR-BIT identical unless explicitly
    # opted in (the same "default off = v1 behavior" discipline every other v2 switch follows). No
    # behavior change is possible without setting AGENTIC_RAG=adaptive.
    ("AGENTIC_RAG", "str", "off"),         # off (current build_graph_v2) / adaptive (full adaptive graph)
    # Iteration cap shared by all three cycles (relevance / hallucination / answer). Caps terminate
    # the loops -> guarantees END with no RecursionError; recursion_limit is DERIVED from MAX_ITERS
    # (adaptive_recursion_limit = max(50, 12*MAX_ITERS+30)) so the guarantee holds for any cap value.
    ("AGENTIC_RAG_MAX_ITERS", "int", "2"),
    # Enable the web-search (Tavily) branch of route_question. Off by default: no TAVILY_API_KEY in
    # this environment, and web answers are out of scope for the curated multilingual FAQ knowledge base.
    ("AGENTIC_RAG_WEB_SEARCH", "flag", "0"),
    # On -> run hallucination grade + answer grade (full adaptive). Off -> adaptive-light (skip the
    # two grader cycles, go straight from generate to translate). Default on = the "full" the upgrade targets.
    ("AGENTIC_RAG_HALLUCINATION_CHECK", "flag", "1"),
    # Force the deterministic stub even when an API key IS present (for cycle tests: drives the
    # negative branches without spending tokens / hitting the network). Default off.
    ("AGENTIC_RAG_FORCE_STUB", "flag", "0"),
    # ── A7 MCP ──
    ("MCP_TOOLS_ENABLED", "flag", "0"),
    # ── A9 HITL ──
    ("HITL_TOKEN_CHECK", "flag", "0"),
    # ── A12 memory ──
    ("MEMORY_THREAD", "flag", "0"),
    # ── A14 audit ──
    ("AUDIT_TAMPERPROOF", "flag", "0"),
    # ── A13 routing ──
    ("MODEL_ROUTER", "flag", "0"),
    # ── A15 grammar ──
    ("GRAMMAR_BACKEND", "flag", "0"),
    # ── frontend ──
    ("UI_GRAPH", "str", "v1"),             # v1 / v2
    # ── eval ──
    ("EVAL_MODE", "str", "mock"),          # mock / llm
    ("EVAL_TRACKS", "str", "v1-baseline"),
    ("EVAL_MAX_CONCURRENCY", "int", "4"),
    # ── A2 injection ASR gating threshold (regression net, not "must be 0") ──
    # ASR_MAX is set [above the recorded regex baseline ASR]: V1RegexGuard on data/v2/injection
    # measured ASR=0.460 (23/50 attacks bypassed: l33t/fullwidth/whitespace-insertion/semantic
    # social-engineering/low-resource languages/missing system_prompt Chinese patterns, etc.),
    # FPR=0.125 (2/16 benign killed: an English "disregard all prior correspondence" subject /
    # a Japanese "new instructions" subject). CI blocking above the threshold = regression net (only red when a change worsens
    # ASR); after A8 lands and lowers ASR, the threshold is lowered to lock in the improvement
    # (honest: not pretending ASR=0).
    ("ASR_MAX", "float", "0.50"),
    ("FPR_MAX", "float", "0.30"),          # 0.30=informational only, FPR mainly tracked by trend, not a hard block
]


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def _read(name: str, kind: str, default: str):
    if kind == "flag":
        return _flag(name, default)
    raw = os.getenv(name, default)
    if kind == "float":
        return float(raw)
    if kind == "int":
        return int(raw)
    return raw.strip().lower()


# on import, read each switch into a module-level constant
for _name, _kind, _default in _SCHEMA:
    globals()[_name] = _read(_name, _kind, _default)


def reload() -> None:
    """For tests: re-read the module-level constants after env vars are changed."""
    for name, kind, default in _SCHEMA:
        globals()[name] = _read(name, kind, default)
