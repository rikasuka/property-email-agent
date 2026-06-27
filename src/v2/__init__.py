"""property-email-agent v2 evolution layer (decoupled, extensible, targeted optimization).

Design principles:
    v2 is a pluggable overlay on top of v1. All v2 capabilities are toggled via environment
    variables (see config.py; all off by default = v1 behavior). v1 source is unchanged —
    v2 reuses v1's node functions / Provider / retrieval and only layers onto extension points
    (composition over inheritance).

Two layers of insight:
    - Provider-level (A4/A5/A8/A13/A15) attaches middleware, graph-agnostic — effective even on
      the unmodified v1 graph.
    - Graph-level (A6 grade→HITL) requires build_graph_v2 to rebuild the topology (reusing v1
      nodes as atoms).

Entry points:
    get_provider_v2()  — wraps the v1 Provider with a middleware chain (A4/A5/A8).
    build_graph_v2()   — rebuilds the graph reusing v1 nodes + CRAG grade conditional edges
                         (A6, landed in the P1 phase).
"""
from __future__ import annotations

from . import config
from .middleware.base import MiddlewareProvider


def _build_middleware_chain() -> list:
    """Assemble the middleware chain according to config switches. Outbound order = list order =
    Spotlighting→PII→Trace.

    Order is a hard invariant: PII mask must precede Trace so the trace records the redacted
    payload (no plaintext PII leaves the system). Spotlighting precedes PII: build the
    data-channel structure first, then sanitize content — the two are orthogonal (structure vs
    content).
    """
    chain: list = []
    if config.SPOTLIGHTING_ENABLED:
        from .middleware.spotlighting import SpotlightingMiddleware
        chain.append(SpotlightingMiddleware())
    if config.PII_MASK != "off":
        from .middleware.pii import PIIMaskMiddleware
        chain.append(PIIMaskMiddleware(backend=config.PII_MASK))
    if config.LANGFUSE_ENABLED:
        from .middleware.trace import LangfuseTraceMiddleware
        chain.append(LangfuseTraceMiddleware())
    return chain


_V2_PROVIDER = None


def get_provider_v2():
    """Return the v2 Provider: the v1 Provider wrapped with a middleware chain.

    - V2_ENABLED=0 or no middleware enabled → returns the v1 Provider directly (v1 behavior,
      zero overhead).
    - Singleton (aligned with v1 get_provider): middleware state / v1 fallback cache must
      persist across nodes.

    How the middleware is actually "engaged" into the running v1 graph: see engage_v2() (NOT
    __provider__ injection — LangGraph filters state by the v1 node's AgentState annotation and
    strips __provider__, so injection has no effect on v1 nodes; engage_v2 rebinds
    workflow.get_provider, the fallback v1 nodes keep for themselves, which is the reliable
    engage point).
    """
    global _V2_PROVIDER
    if _V2_PROVIDER is not None:
        return _V2_PROVIDER
    from ..llm_provider import get_provider
    base = get_provider()
    chain = _build_middleware_chain() if config.V2_ENABLED else []
    if not chain:
        _V2_PROVIDER = base
        return base
    _V2_PROVIDER = MiddlewareProvider(base, chain)
    return _V2_PROVIDER


def engage_v2() -> None:
    """When V2_ENABLED, rebind get_provider in the workflow namespace to a thunk of
    get_provider_v2(), so the v1 five nodes' `state.get("__provider__") or get_provider()`
    actually uses the middleware chain.

    Why rebind get_provider instead of __provider__ injection (honest correction of the prior
    account):
        v1 nodes are annotated `state: AgentState`, while __provider__ is declared only in
        V2AgentState, not in AgentState. LangGraph 1.2.4 filters state by [the schema of the
        node's input annotation] — so __provider__ is [stripped] before reaching the v1 node,
        state.get("__provider__") is always None, and v1 nodes always fall back to
        get_provider().
        (Verified: in the same graph, an unannotated spy node sees __provider__; an
        AgentState-annotated v1 node does not.)
        Hence the reliable engage point is the fallback the v1 nodes [keep for themselves]:
        get_provider(). Rebinding it = full node coverage, and [no v1 source change]
        (workflow.py is untouched; only its module-level get_provider name is rebound at
        runtime).
        get_provider_v2 still calls the original llm_provider.get_provider as inner → no
        recursion.

    Idempotent: skips if already rebound. V2_ENABLED=0 → no rebind (=v1). eval.run does not
    import src.v2 → baseline is unaffected.
    """
    config.reload()
    if not config.V2_ENABLED:
        return
    import src.workflow as _wf
    if getattr(_wf.get_provider, "__v2_engaged__", False):
        return

    def _engaged_get_provider():
        return get_provider_v2()

    _engaged_get_provider.__v2_engaged__ = True
    _engaged_get_provider._v2_original = _wf.get_provider      # restore hook
    _wf.get_provider = _engaged_get_provider


def disengage_v2() -> None:
    """Restore workflow.get_provider (for test teardown)."""
    import src.workflow as _wf
    cur = _wf.get_provider
    if getattr(cur, "__v2_engaged__", False) and hasattr(cur, "_v2_original"):
        _wf.get_provider = cur._v2_original


def reset_provider_v2_cache() -> None:
    """For tests: clear the v2 provider cache so the next get_provider_v2 reassembles per current env."""
    global _V2_PROVIDER
    _V2_PROVIDER = None


def run_email_v2(email_text: str, email_id: str, thread_id: str = "demo",
                 resume_value=None) -> dict:
    """v2 programmatic entry point (engage middleware + recall/persist thread memory + run the
    v2 graph). See runtime.run_email_v2."""
    from .runtime import run_email_v2 as _run
    return _run(email_text, email_id, thread_id, resume_value)
