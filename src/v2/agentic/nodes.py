"""Adaptive Agentic RAG nodes (override EVOLUTION_v2.md §A6).

These implement the LangGraph official adaptive-RAG reference node set:
    route_question -> retrieve (or web_search or direct) -> grade_documents (relevance) ->
    {generate | transform_query -> retrieve} ; generate -> hallucination_grade ->
    {answer_grade | generate(regen)} ; answer_grade -> {translate | transform_query -> retrieve}

INTENT (why each node has BOTH a real-LLM path and a deterministic stub):
    This environment has no API key, so the real path is unreachable in tests/eval. But the loops
    must still be EXERCISABLE to prove the graph actually cycles (not just a forward DAG). So every
    grader has a deterministic stub that runs by default, and tests monkeypatch a node to force the
    negative branch. The stubs lean "positive" (relevant/grounded/useful) by default so a normal run
    terminates quickly through generate->translate; they can be driven negative for cycle tests.

Governance: every grader calls build_chat_model(); when it returns None (no key / forced) the stub
runs and NO ChatOpenAI.invoke happens. Real-path grader inputs are masked via mask_for_grader().
"""
from __future__ import annotations

import logging

from ...rag import _tokenize
from ...workflow import node_generate
from .. import config
from .llm import (AnswerGrade, HallucinationGrade, RelevanceGrade, RouteDecision,
                  RewrittenQuery, build_chat_model, mask_for_grader)

logger = logging.getLogger("v2.agentic.nodes")


def _max_iters() -> int:
    try:
        config.reload()
        return int(config.AGENTIC_RAG_MAX_ITERS)
    except Exception:  # noqa: BLE001
        return 2


def _question(state) -> str:
    return state.get("retrieval_query") or state.get("email_text", "")


def _invoke_structured(model, schema, system: str, user: str):
    """Invoke model.with_structured_output(schema); return parsed obj or None on any failure.

    user input is PII-masked first (governance boundary: graders sit outside the middleware chain).

    method="function_calling" is set explicitly because the default ("json_schema" response_format)
    is rejected by DeepSeek (400 "This response_format type is unavailable now") and other
    OpenAI-compatible endpoints; tool/function-calling is supported by both DeepSeek and OpenAI, so it
    is the portable choice. If an endpoint lacks tool-calling entirely the except below catches it and
    the caller falls back to the deterministic stub (graph never crashes).
    """
    try:
        masked = mask_for_grader(user)
        return model.with_structured_output(schema, method="function_calling").invoke(
            [{"role": "system", "content": system}, {"role": "user", "content": masked}])
    except Exception as exc:  # noqa: BLE001 - any LLM failure -> None -> caller uses stub
        logger.warning("structured grader (%s) failed (%s); falling back to stub",
                       schema.__name__, exc)
        return None


# --------------------------------------------------------------------------- #
# 1. route_question
# --------------------------------------------------------------------------- #


_GREETING_HINTS = ("hello", "hi ", "thank", "thanks", "こんにちは", "ありがとう", "안녕", "你好", "谢谢")


def node_route_question(state) -> dict:
    """Decide retrieval source. Real path uses RouteDecision structured output; stub uses keywords.

    The stub NEVER picks web_search when there is no Tavily tool (honest: no key => no web branch).
    Sets retrieval_query = email_text (the initial query the retrieve/rewrite cycle mutates).
    """
    email = state.get("email_text", "")
    model = build_chat_model()
    web_ok = False
    try:
        from .web import build_web_tool
        web_ok = build_web_tool() is not None
    except Exception:  # noqa: BLE001
        web_ok = False

    if model is not None:
        system = ("You route a customer email about property management. "
                  "vector_search = answerable from the local FAQ (repair/rent/contract/complaint/move-out); "
                  "web_search = needs current/external information; "
                  "direct_answer = greeting/chitchat/no knowledge needed.")
        obj = _invoke_structured(model, RouteDecision, system, email)
        if obj is not None:
            route = obj.route
            if route == "web_search" and not web_ok:
                route = "vector_search"          # no Tavily => cannot honor web; fall back to local
            decision = route
        else:
            decision = _stub_route(email, web_ok)
    else:
        decision = _stub_route(email, web_ok)

    state.setdefault("timeline", []).append({
        "step": "route_question", "input_summary": email[:120],
        "output": {"route_decision": decision, "web_available": web_ok},
        "latency_ms": 0.0, "degraded": model is None,
        "note": "stub route" if model is None else "llm route",
    })
    # retrieval_query seeds the retrieve/rewrite cycle (mutated by transform_query on later iters)
    return {"route_decision": decision, "retrieval_query": email}


def _stub_route(email: str, web_ok: bool) -> str:
    low = email.lower()
    # chitchat/greeting => direct answer; otherwise local FAQ; web only if a tool exists AND the
    # question explicitly asks for current/external info (stub stays conservative).
    if any(h in low for h in _GREETING_HINTS) and len(low) < 80:
        return "direct_answer"
    if web_ok and any(w in low for w in ("latest", "current", "today", "news", "最新", "今日")):
        return "web_search"
    return "vector_search"


# --------------------------------------------------------------------------- #
# 2. node_retrieve_v2 lives in retriever.py; 3. node_web_search here
# --------------------------------------------------------------------------- #


def node_web_search(state) -> dict:
    """Web branch: Tavily results as context. No tool => empty context + timeline note (never raises)."""
    from .web import build_web_tool
    tool = build_web_tool()
    question = _question(state)
    web_context: list = []
    note = "no web tool (disabled/no key) -> empty"
    if tool is not None:
        try:
            # Governance: the raw query is the tenant email (seeded by node_route_question) and may
            # carry PII. Mask before the external Tavily HTTP egress, mirroring the grader discipline.
            # Tavily returns web pages (never tenant PII), so no unmask is needed on the response.
            raw = tool.invoke(mask_for_grader(question)) or []
            for r in raw:
                web_context.append({
                    "content": str(r.get("content", "")),
                    "source": str(r.get("url", "web")),
                    "similarity": 0.0,
                })
            note = f"tavily {len(web_context)} results"
        except Exception as exc:  # noqa: BLE001
            note = f"web_search failed ({exc}) -> empty"
            web_context = []
    state.setdefault("timeline", []).append({
        "step": "web_search", "input_summary": question[:120],
        "output": {"hits": len(web_context)}, "latency_ms": 0.0,
        "degraded": tool is None, "note": note,
    })
    return {"web_context": web_context}


# --------------------------------------------------------------------------- #
# 4. grade_documents (relevance) — relevance cycle verdict
# --------------------------------------------------------------------------- #


def _threshold() -> float:
    try:
        config.reload()
        return float(config.GRADE_INSUFFICIENT_THRESHOLD)
    except Exception:  # noqa: BLE001
        return 0.35


def node_grade_documents_relevance(state) -> dict:
    """Grade whether retrieved docs are relevant. Real path: per-doc RelevanceGrade. Stub: similarity rule.

    documents_relevant = True if ANY doc is relevant (one good hit is enough to generate).
    """
    docs = state.get("rag_context", []) or []
    question = _question(state)
    model = build_chat_model()
    relevant = False

    if model is not None and docs:
        for d in docs:
            obj = _invoke_structured(
                model, RelevanceGrade,
                "You grade whether a retrieved document is relevant to answering the question.",
                f"Question: {question}\nDocument: {d.get('content','')}")
            if obj is not None and obj.relevant:
                relevant = True
                break
        # if all structured calls failed (obj None), fall through to stub rule
        if not relevant:
            relevant = _stub_relevant(docs)
    else:
        relevant = _stub_relevant(docs)

    iters = int(state.get("grade_iters", 0))
    state.setdefault("timeline", []).append({
        "step": "grade_relevance", "input_summary": f"n_docs={len(docs)}",
        "output": {"documents_relevant": relevant, "grade_iters": iters},
        "latency_ms": 0.0, "degraded": model is None,
        "note": ("stub " if model is None else "llm ") + ("relevant" if relevant else "irrelevant"),
    })
    return {"documents_relevant": relevant}


def _stub_relevant(docs) -> bool:
    """Deterministic relevance: any doc with similarity >= relevance threshold. Reuses grade.py threshold."""
    thr = _threshold()
    return any(float(d.get("similarity", 0.0)) >= thr for d in docs)


# --------------------------------------------------------------------------- #
# 5. transform_query (query rewrite) — drives the corrective re-retrieve
# --------------------------------------------------------------------------- #


_FILLER = {"the", "a", "an", "to", "please", "of", "and", "is", "are", "を", "に", "の", "は", "が"}


def node_transform_query(state) -> dict:
    """Rewrite the query for a better retrieve. Real path: RewrittenQuery. Stub: 3 deterministic strategies.

    Increments grade_iters (the retrieve-side loop budget shared by the relevance and answer cycles).
    """
    question = _question(state)
    category = state.get("classification", {}).get("category", "")
    model = build_chat_model()
    iters = int(state.get("grade_iters", 0))

    if model is not None:
        obj = _invoke_structured(
            model, RewrittenQuery,
            "Rewrite the customer question into an optimized retrieval query for a property-management "
            "FAQ. Keep the language; add specific keywords; remove filler.",
            question)
        rewritten = obj.query if obj is not None else _stub_rewrite(question, category, iters)
    else:
        rewritten = _stub_rewrite(question, category, iters)

    state.setdefault("timeline", []).append({
        "step": "transform_query", "input_summary": question[:80],
        "output": {"rewritten_query": rewritten, "grade_iters": iters + 1},
        "latency_ms": 0.0, "degraded": model is None,
        "note": ("stub rewrite" if model is None else "llm rewrite") + f" (iter {iters + 1})",
    })
    return {"retrieval_query": rewritten, "grade_iters": iters + 1}


def _stub_rewrite(question: str, category: str, iters: int) -> str:
    """Three deterministic strategies cycle by iteration (deterministic => reproducible eval)."""
    toks = [t for t in _tokenize(question) if t and t.lower() not in _FILLER]
    strat = iters % 3
    if strat == 0:
        # add the classified category as a strong keyword
        return f"{question} ({category})" if category else question
    if strat == 1:
        # drop filler tokens
        return " ".join(toks) if toks else question
    # strat == 2: repeat with token emphasis
    return " ".join(toks * 1) if toks else question


# --------------------------------------------------------------------------- #
# 6. node_generate_v2 — delegates to v1 node_generate (stays under middleware governance)
# --------------------------------------------------------------------------- #


def node_generate_v2(state) -> dict:
    """Generate the draft. Merges web_context into rag_context, then delegates to v1 node_generate.

    Why delegate to v1 node_generate: generation must stay governed by the engage_v2 PII/Spotlighting/
    Trace middleware chain (which wraps the 5 Protocol methods incl. generate_draft). v1 node_generate
    calls provider.generate_draft through get_provider() — which is exactly the governed entry point
    after engage_v2(). So we reuse it rather than re-implementing generation (v1 frozen, behavior kept).
    Increments gen_iters (the hallucination/regen loop budget).
    """
    web = state.get("web_context") or []
    if web:
        # merge web results into rag_context for this generation (does not need to persist to channel)
        state["rag_context"] = list(state.get("rag_context") or []) + web
    out = node_generate(state)
    out["gen_iters"] = int(state.get("gen_iters", 0)) + 1
    return out


# --------------------------------------------------------------------------- #
# 7. hallucination_grade — cycle 2 verdict
# --------------------------------------------------------------------------- #


def node_hallucination_grade(state) -> dict:
    """Grade whether the draft is grounded in retrieved docs. Real: HallucinationGrade. Stub: token overlap."""
    draft = state.get("draft", "") or ""
    docs = (state.get("rag_context") or []) + (state.get("web_context") or [])
    model = build_chat_model()
    grounded = False

    if model is not None:
        corpus = " ".join(str(d.get("content", "")) for d in docs)
        obj = _invoke_structured(
            model, HallucinationGrade,
            "Grade whether the answer is fully grounded in (supported by) the retrieved documents. "
            "grounded=yes only if every claim in the answer is supported.",
            f"Documents: {corpus}\nAnswer: {draft}")
        grounded = obj.grounded if obj is not None else _stub_grounded(draft, docs)
    else:
        grounded = _stub_grounded(draft, docs)

    state.setdefault("timeline", []).append({
        "step": "hallucination_grade", "input_summary": draft[:80],
        "output": {"hallucination_grounded": grounded},
        "latency_ms": 0.0, "degraded": model is None,
        "note": ("stub " if model is None else "llm ") + ("grounded" if grounded else "not grounded"),
    })
    return {"hallucination_grounded": grounded}


def _stub_grounded(draft: str, docs) -> bool:
    """Deterministic grounding: draft shares >=1 content token with the docs. No docs => grounded (lean positive)."""
    if not docs:
        return True
    dtoks = {t for t in _tokenize(draft) if len(t) > 1}
    corpus = " ".join(str(d.get("content", "")) for d in docs)
    ctoks = {t for t in _tokenize(corpus) if len(t) > 1}
    return bool(dtoks & ctoks) or not dtoks


# --------------------------------------------------------------------------- #
# 8. answer_grade — cycle 3 verdict
# --------------------------------------------------------------------------- #


def node_answer_grade(state) -> dict:
    """Grade whether the draft resolves the question. Real: AnswerGrade. Stub: non-empty draft => useful."""
    draft = state.get("draft", "") or ""
    question = _question(state)
    model = build_chat_model()
    useful = False

    if model is not None:
        obj = _invoke_structured(
            model, AnswerGrade,
            "Grade whether the answer usefully addresses the customer's question.",
            f"Question: {question}\nAnswer: {draft}")
        useful = obj.useful if obj is not None else _stub_useful(draft)
    else:
        useful = _stub_useful(draft)

    state.setdefault("timeline", []).append({
        "step": "answer_grade", "input_summary": draft[:80],
        "output": {"answer_useful": useful},
        "latency_ms": 0.0, "degraded": model is None,
        "note": ("stub " if model is None else "llm ") + ("useful" if useful else "not useful"),
    })
    return {"answer_useful": useful}


def _stub_useful(draft: str) -> bool:
    """Deterministic usefulness: a non-empty draft is considered useful (lean positive => terminates).
    Tests force the negative branch by monkeypatching this node."""
    return bool(draft.strip())


# --------------------------------------------------------------------------- #
# 9. node_translate_v2 — DeepSeek-robust translate (fixes v1 BUG#3 from the v2 side)
# --------------------------------------------------------------------------- #
# INTENT: v1 node_translate calls provider.translate -> v1 _chat, whose json_object tier makes
# DeepSeek non-deterministically return PLAIN TEXT for translation tasks (a natural text task) ->
# JSON parse failure -> flaky deterministic fallback (BUG#3). v1 is FROZEN, so the adaptive graph wires
# THIS node instead of v1 node_translate. It is interface-compatible (returns email_ja/draft_ja/degraded)
# and timeline-step-compatible (same step names translate_email_to_ja / translate_draft_to_ja).
#
# Two structural improvements over v1 translate:
#   (a) JA source -> skip the LLM call entirely. v1 called translate unconditionally even for JA (then
#       discarded the result for draft_ja), wasting a call and setting a misleading `degraded=True`
#       flag. v2 skips it: draft_ja = draft (already JA), no call, no false flag.
#   (b) non-JA source -> PLAIN-TEXT translation via build_chat_model().invoke() (no structured output),
#       which DeepSeek returns reliably. This sidesteps the json_object flakiness that caused BUG#3.
#
# Governance (matches v1's governed translate, applied manually because this call is outside the
# engage_v2 middleware chain — same boundary as the graders): mask PII outbound (vault), translate,
# unmask inbound. The LLM sees only [PII_*] tokens; the returned translation has real values restored
# via the same _mask_text/_unmask_text pairing the PIIMaskMiddleware uses.


def _v2_translate_plain(model, text: str, target_lang: str) -> str:
    """Plain-text translation via the DeepSeek-capable chat model (no structured output).

    Why plain text: v1's structured (json_object) path is flaky under DeepSeek for translation (BUG#3);
    plain-text invoke returns reliable translations. Governance = mask -> translate -> unmask, mirroring
    v1's governed translate. Returns ``[deterministic] <text>`` on any failure (never raises).
    """
    from .. import config
    config.reload()
    lang_name = {"ja": "日语", "zh": "中文", "en": "英语", "ko": "韩语"}.get(target_lang, "英语")
    system = (f"把用户内容翻译成{lang_name}。商务邮件请用敬语(日语用敬語/keigo)。"
              "只输出译文本身,不要解释、不要引号、不要任何前后缀标记。")
    try:
        payload = text[:2000]
        vault = {"by_value": {}, "by_token": {}, "counter": {}}
        if str(config.PII_MASK).lower() != "off":
            from ..middleware.pii import RegexPIIDetector, _mask_text
            payload = _mask_text(payload, RegexPIIDetector(), vault)
        resp = model.invoke([{"role": "system", "content": system},
                             {"role": "user", "content": payload}])
        content = (getattr(resp, "content", None) or str(resp)).strip()
        if vault.get("by_token"):
            from ..middleware.pii import _unmask_text
            content = _unmask_text(content, vault)
        return content
    except Exception as exc:  # noqa: BLE001 - any failure -> deterministic passthrough, never crash the graph
        logger.warning("v2 translate failed (%s); deterministic passthrough", exc)
        return f"[deterministic] {text}"


def node_translate_v2(state) -> dict:
    """v2 translate (DeepSeek-robust). See module section 9 above for the full intent/BUG#3 rationale.

    - JA source: skip the LLM entirely (draft_ja = draft, email_ja = marker) -> no call, no false flag.
    - non-JA source: plain-text translation via build_chat_model(); no key -> deterministic passthrough.
    """
    lang = state.get("language", {}).get("language", "en")
    out: dict = {"degraded": False}
    timeline = state.setdefault("timeline", [])

    if lang == "ja":
        out["email_ja"] = "(原文为日语)"
        out["draft_ja"] = state.get("draft", "")
        timeline.append({
            "step": "translate_draft_to_ja", "input_summary": "ja source -> skip LLM",
            "output": {"draft_ja_len": len(out["draft_ja"])}, "latency_ms": 0.0,
            "degraded": False, "note": "v2: ja source, draft already ja, no translate call",
        })
        return out

    model = build_chat_model()
    if model is None:
        out["email_ja"] = f"[deterministic] {state.get('email_text', '')}"
        out["draft_ja"] = f"[deterministic] {state.get('draft', '')}"
        out["degraded"] = True
        timeline.append({
            "step": "translate_email_to_ja", "input_summary": "no key",
            "output": {}, "latency_ms": 0.0, "degraded": True,
            "note": "v2: no key -> deterministic passthrough (no real translation)",
        })
        timeline.append({
            "step": "translate_draft_to_ja", "input_summary": "no key",
            "output": {}, "latency_ms": 0.0, "degraded": True,
            "note": "v2: no key -> deterministic passthrough",
        })
        return out

    email_ja = _v2_translate_plain(model, state.get("email_text", ""), "ja")
    draft_ja = _v2_translate_plain(model, state.get("draft", ""), "ja")
    out["email_ja"] = email_ja
    out["draft_ja"] = draft_ja
    timeline.append({
        "step": "translate_email_to_ja", "input_summary": (state.get("email_text") or "")[:60],
        "output": {"email_ja_len": len(email_ja)}, "latency_ms": 0.0,
        "degraded": False, "note": "v2 llm translate (plain text)",
    })
    timeline.append({
        "step": "translate_draft_to_ja", "input_summary": (state.get("draft") or "")[:60],
        "output": {"draft_ja_len": len(draft_ja)}, "latency_ms": 0.0,
        "degraded": False, "note": "v2 llm translate (plain text)",
    })
    return out
