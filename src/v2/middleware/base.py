"""Middleware chain skeleton (chain of responsibility pattern) — the core of v2 decoupling.

Design intent (maps to the "decoupling refactor"):
    v1's LLMProvider was a single chokepoint — every node did `state.get("__provider__") or get_provider()`.
    v2 wraps it with MiddlewareProvider, implementing the same LLMProvider Protocol:
    PII masking (A5) / Spotlighting (A8) / Trace (A4) are each attached as pluggable middleware,
    so wrapping it once covers every LLM call — a unified governance point across the prompt/tool/memory channels.

Call flow (taking chain=[spotlighting, pii, trace] as an example):
    Outbound (args → LLM):  spotlighting wraps the data structure first → pii masks → trace records last (on the already-masked payload)
    Inbound (LLM → result): reversed — trace records the result → pii unmasks → spotlighting passes through
    Hard invariant: PII mask must run before Trace (Trace never persists plaintext PII) — asserted by test_middleware_chain.

Why mask/unmask pairing + a local ctx:
    The vault (a reversible mapping) built by mask within a single method call is consumed immediately by unmask to reverse the masking; ctx lives only on
    this call stack — not across calls, not across nodes — making it thread-safe by nature, globally stateless, and each middleware independently unit-testable.
"""
from __future__ import annotations

from typing import Any, Protocol

from ...llm_provider import LLMProvider, LLMResult


class Middleware(Protocol):
    """A single middleware: transforms args on the outbound path, transforms result on the inbound path. mask/unmask are paired (ctx of the same call)."""

    name: str

    def mask(self, method: str, args: tuple, kwargs: dict) -> tuple[tuple, dict, dict]:
        """Outbound: transforms args/kwargs, returns (new_args, new_kwargs, ctx); ctx is consumed by the paired unmask."""
        ...

    def unmask(self, method: str, result: LLMResult, ctx: dict) -> LLMResult:
        """Inbound: transforms or observes result (returns as-is when passing through)."""
        ...


class PassthroughMiddleware:
    """Default middleware: does nothing. Used as a placeholder/test reference."""

    name = "passthrough"

    def mask(self, method: str, args: tuple, kwargs: dict) -> tuple[tuple, dict, dict]:
        return args, kwargs, {}

    def unmask(self, method: str, result: LLMResult, ctx: dict) -> LLMResult:
        return result


class MiddlewareProvider:
    """Wraps an LLMProvider + a middleware chain, implementing the same LLMProvider Protocol.

    How it "plugs into" the v1 graph (correcting the earlier claim honestly):
        Not via __provider__ injection. v1 nodes are annotated `state: AgentState`, while __provider__ is declared
        only on V2AgentState, not on AgentState — LangGraph filters state by the node's input-annotation schema and
        [strips] __provider__, so state.get("__provider__") is always None inside v1 nodes, and the node always falls
        back to [its own] get_provider() fallback. The reliable engage point is that fallback:
        `src.v2.engage_v2()` rebinds the get_provider in the workflow namespace → this provider, leaving v1 source untouched
        and covering all five nodes. get_provider_v2 still uses the original llm_provider.get_provider as its inner (no recursion).

    With an empty chain, behavior is bit-for-bit identical to the bare provider (see test_provider_inject_passthrough).
    """

    name = "v2-middleware"

    def __init__(self, inner: LLMProvider, chain: list | None = None):
        self._inner = inner
        self._chain = list(chain or [])

    @property
    def chain_names(self) -> list[str]:
        return [getattr(mw, "name", "?") for mw in self._chain]

    def _call(self, method: str, *args, **kwargs):
        ctxs: list[tuple[Any, dict]] = []
        for mw in self._chain:                       # Outbound: chain order (spotlighting→pii→trace)
            args, kwargs, ctx = mw.mask(method, args, kwargs)
            ctxs.append((mw, ctx))
        result = getattr(self._inner, method)(*args, **kwargs)
        for mw, ctx in reversed(ctxs):               # Inbound: reversed (trace→pii→spotlighting)
            result = mw.unmask(method, result, ctx)
        return result

    # ---- LLMProvider Protocol five methods (signatures aligned with src.llm_provider.LLMProvider) ----
    def classify(self, email_text: str) -> LLMResult:
        return self._call("classify", email_text)

    def detect_language(self, email_text: str) -> LLMResult:
        return self._call("detect_language", email_text)

    def generate_draft(self, email_text: str, category: str,
                       context: list[dict], lang: str) -> LLMResult:
        return self._call("generate_draft", email_text, category, context, lang)

    def translate(self, text: str, target_lang: str) -> LLMResult:
        return self._call("translate", text, target_lang)

    def risk_check(self, draft: str, email_text: str) -> LLMResult:
        return self._call("risk_check", draft, email_text)
