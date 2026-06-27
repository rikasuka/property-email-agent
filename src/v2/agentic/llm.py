"""ChatModel factory + grader schemas for the adaptive graders.

INTENT (why this is separate from llm_provider.OpenAIProvider):
    The adaptive graders (route/relevance/rewrite/hallucination/answer) use LangChain's
    ChatModel.with_structured_output(pydantic_model) idiom — the official adaptive-RAG reference's
    grading pattern. These are NEW kinds of LLM calls that are NOT among the 5 LLMProvider Protocol
    methods (classify/detect_language/generate_draft/translate/risk_check), so they cannot reuse
    OpenAIProvider's call path. We therefore build a ChatOpenAI configured to MIRROR OpenAIProvider
    field-for-field (same model/key/timeout/no-base_url/max_retries) so behavior is consistent and no
    second, divergent client config exists.

Degradation (the structural fix for §A6's timeout worry):
    build_chat_model() returns None when: no OPENAI_API_KEY, or FORCE_DETERMINISTIC=1, or
    AGENTIC_RAG_FORCE_STUB=1. Every grader checks `if model is None` and runs a deterministic stub
    instead. No key => no HTTP call => no Windows timeout. This is the same discipline as
    DeterministicProvider, applied to the graders.

Governance boundary (CRITICAL):
    These graders call ChatOpenAI directly, OUTSIDE the engage_v2 PII->Spotlighting->Trace middleware
    chain (which only wraps the 5 Protocol methods). So when PII_MASK!="off" each grader MUST manually
    mask its inputs via mask_for_grader() (reuses RegexPIIDetector). Spotlighting (a prompt-structure
    defense) is intentionally NOT applied to grader prompts — an honest gap, documented in __init__.
"""
from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field

logger = __import__("logging").getLogger("v2.agentic.llm")


# --------------------------------------------------------------------------- #
# ChatModel factory (mirrors src/llm_provider.py OpenAIProvider field-for-field)
# --------------------------------------------------------------------------- #


def build_chat_model():
    """Return a ChatOpenAI mirroring OpenAIProvider's config, or None to force deterministic stub.

    Returns None (=> stub) when: OPENAI_API_KEY unset, FORCE_DETERMINISTIC=1, or
    AGENTIC_RAG_FORCE_STUB=1. Returning None — not raising — is the contract every grader relies on.
    """
    from .. import config
    config.reload()

    if os.getenv("FORCE_DETERMINISTIC", "0") == "1":
        return None
    if getattr(config, "AGENTIC_RAG_FORCE_STUB", 0):
        return None
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    # Field-for-field mirror of OpenAIProvider.__init__ (src/llm_provider.py ~L341-358):
    #   model  = OPENAI_MODEL (default gpt-4o-mini placeholder — set OPENAI_MODEL for a real demo)
    #   timeout = OPENAI_TIMEOUT (default 20s)
    #   api_key = OPENAI_API_KEY
    #   no base_url (same as OpenAIProvider)
    #   max_retries = 2
    try:
        from langchain_openai import ChatOpenAI
    except Exception as exc:  # noqa: BLE001 - langchain_openai not importable -> stub
        logger.warning("langchain_openai unavailable (%s); graders will use deterministic stubs.", exc)
        return None

    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        api_key=api_key,
        timeout=float(os.getenv("OPENAI_TIMEOUT", "20.0")),
        max_retries=2,
    )


# --------------------------------------------------------------------------- #
# Grader output schemas (pydantic v2; used with with_structured_output on the real path)
# --------------------------------------------------------------------------- #


class RouteDecision(BaseModel):
    """route_question verdict: which retrieval source to use for this query."""
    route: Literal["vector_search", "web_search", "direct_answer"] = Field(
        description="vector_search=local FAQ, web_search=web (Tavily), direct_answer=no retrieval")


class RelevanceGrade(BaseModel):
    """Per-document relevance grade (CRAG grade_documents). yes=relevant to the question."""
    relevant: bool = Field(description="Is this document relevant to answering the question?")


class RewrittenQuery(BaseModel):
    """query-rewrite output (CRAG transform_query): an optimized retrieval query."""
    query: str = Field(description="The rewritten/optimized retrieval query")


class HallucinationGrade(BaseModel):
    """Whether the generated answer is grounded in the retrieved documents."""
    grounded: bool = Field(description="Is the answer fully supported by the retrieved documents?")


class AnswerGrade(BaseModel):
    """Whether the generated answer actually resolves the user's question."""
    useful: bool = Field(description="Does the answer usefully address the question?")


# --------------------------------------------------------------------------- #
# Manual PII masking for grader inputs (governance boundary mitigation)
# --------------------------------------------------------------------------- #


def mask_for_grader(text: str) -> str:
    """Mask PII in a grader's input text when PII_MASK!="off".

    Why manual: graders call ChatOpenAI outside the middleware chain, so the PII middleware does not
    cover them. We reuse the SAME regex detector the PII middleware uses, so masking is consistent.
    This is one-directional masking (graders never produce tenant PII in their structured outputs:
    they return booleans/short labels), so no unmask is needed — unlike the draft-generation path.
    Returns the text unchanged when PII_MASK=off (the default).
    """
    from .. import config
    config.reload()
    if str(config.PII_MASK).lower() == "off":
        return text
    try:
        from ..middleware.pii import RegexPIIDetector
        detector = RegexPIIDetector()
        spans = detector.find(text)
        if not spans:
            return text
        # Reuse the PII middleware's masking convention (token shape [PII_TYPE_N])
        vault = {"by_value": {}, "by_token": {}, "counter": {}}
        from ..middleware.pii import _mask_text
        return _mask_text(text, detector, vault)
    except Exception as exc:  # noqa: BLE001 - masking must never break grading
        logger.warning("mask_for_grader failed (%s); passing UNMASKED text to grader (audit this)", exc)
        return text
