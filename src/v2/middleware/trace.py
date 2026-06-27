"""A4 Langfuse trace + prompt_sha8 middleware.

Targets v1 pain points: no trace, invisible silent-degradation paths, and
failures discovered only by luck in post-hoc manual load tests.
Mounted at the [outermost] layer of the middleware chain (last on egress,
first on ingress), so it records the [post-masking] payload —
the trace store never holds plaintext PII (APPI closed loop) and stamps the
prompt_sha8 fingerprint (reproducible).

Hard chain-order invariant: trace MUST run after pii (so mask-on-egress
receives already-masked args) — test_trace asserts that trace records
contain no original PII.
"""
from __future__ import annotations

from ...llm_provider import LLMResult
from ..observability.langfuse_handler import get_trace_handler
from ..observability.prompt_hash import prompt_sha8

# Indices of content-bearing args (consistent with pii.py), used to build the trace summary
_CONTENT: dict[str, tuple[int, ...]] = {
    "classify": (0,),
    "detect_language": (0,),
    "generate_draft": (0,),
    "translate": (0,),
    "risk_check": (0, 1),
}
_MAX_SUMMARY = 400


def _summarize(method: str, args: tuple) -> str:
    parts: list[str] = []
    for i in _CONTENT.get(method, ()):
        if i < len(args):
            v = args[i]
            if isinstance(v, str):
                parts.append(v)
            elif isinstance(v, list):
                parts.append(f"[ctx:{len(v)}]")
    s = " | ".join(parts)
    return s[:_MAX_SUMMARY]


class LangfuseTraceMiddleware:
    """trace middleware: does not transform data, only observes and records trace spans."""

    name = "trace"

    def __init__(self, handler=None):
        self._handler = handler or get_trace_handler()

    def mask(self, method: str, args: tuple, kwargs: dict) -> tuple[tuple, dict, dict]:
        summary = _summarize(method, args)          # args already masked by upstream pii at this point (guaranteed by chain order)
        sha8 = prompt_sha8(summary)
        span = self._handler.start(method, sha8, summary)
        return args, kwargs, {"span": span}

    def unmask(self, method: str, result: LLMResult, ctx: dict) -> LLMResult:
        span = ctx.get("span")
        if span is not None:
            try:
                self._handler.end(span, result)
            except Exception:
                pass                               # trace failure must never affect the main flow
        return result
