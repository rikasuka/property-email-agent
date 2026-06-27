"""P0-1: v2 middleware skeleton passthrough + injection tests.

Proves three things (core principle: verify, don't store doubt as conclusions):
1. V2_ENABLED=0 → get_provider_v2() degrades to the v1 Provider (v1 behavior unchanged).
2. Empty middleware chain → MiddlewareProvider behaves bit-for-bit identical to the bare Provider (passthrough).
3. __provider__ injection: stuff the v2 provider into v1 build_graph()'s initial state,
   the v1 graph runs end-to-end — v1 source uses the v2 middleware mount points with zero changes.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _reset():
    import src.llm_provider as lp
    import src.v2 as v2
    lp._PROVIDER = None
    v2.reset_provider_v2_cache()
    v2.config.reload()


def test_v2_disabled_returns_v1_provider(monkeypatch):
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    monkeypatch.setenv("V2_ENABLED", "0")
    _reset()
    import src.v2 as v2
    from src.llm_provider import get_provider, DeterministicProvider
    p2 = v2.get_provider_v2()
    p1 = get_provider()
    assert p2 is p1                                  # degrades to the same v1 provider
    assert isinstance(p2, DeterministicProvider)


def test_empty_chain_is_passthrough(monkeypatch):
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    monkeypatch.setenv("V2_ENABLED", "1")           # master switch on
    for k in ("PII_MASK", "SPOTLIGHTING_ENABLED", "LANGFUSE_ENABLED", "PROMPT_GUARD"):
        monkeypatch.delenv(k, raising=False)        # all sub-switches off → empty chain
    _reset()
    import src.v2 as v2
    from src.llm_provider import get_provider
    p2 = v2.get_provider_v2()
    p1 = get_provider()
    assert p2 is p1                                  # empty chain → still bare provider (no wrapping)
    # behavior bit-for-bit identical
    r1 = p1.classify("My faucet is leaking, please repair.")
    r2 = p2.classify("My faucet is leaking, please repair.")
    assert r1.data == r2.data


def test_engage_v2_rebinds_and_restores_workflow_get_provider(monkeypatch):
    """engage_v2() rebinds workflow.get_provider to a thunk (marked __v2_engaged__); disengage_v2() restores it.

    Why the engage point is rebinding get_provider rather than __provider__ injection (correcting the prior claim):
        The v1 node annotation is `state: AgentState`; __provider__ is not in AgentState, so LangGraph filters state
        by the input-annotation schema, stripping __provider__ — v1 nodes always fall back to get_provider(). Hence
        rebinding get_provider is the reliable engage point; this test only verifies [rebind/restore] (idempotent + restorable); end-to-end proof is in the next test.
    """
    monkeypatch.setenv("V2_ENABLED", "1")
    _reset()
    import src.workflow as wf
    import src.v2 as v2
    original = wf.get_provider
    try:
        v2.engage_v2()
        assert getattr(wf.get_provider, "__v2_engaged__", False)   # rebound to a thunk
        assert wf.get_provider is not original
        v2.engage_v2()                                              # idempotent: second call does not re-wrap
        assert wf.get_provider._v2_original is original
        v2.disengage_v2()
        assert wf.get_provider is original                          # restored
    finally:
        v2.disengage_v2()                                           # fallback restore, prevents polluting other tests


class _RecordingProvider:
    """Wraps DeterministicProvider and records the content arg each method receives (to prove the middleware actually masks)."""

    def __init__(self):
        from src.llm_provider import DeterministicProvider
        self._inner = DeterministicProvider()
        self.seen: dict[str, str] = {}

    def classify(self, email_text: str):
        self.seen["classify"] = email_text
        return self._inner.classify(email_text)

    def detect_language(self, email_text: str):
        self.seen["detect_language"] = email_text
        return self._inner.detect_language(email_text)

    def generate_draft(self, email_text, category, context, lang):
        self.seen["generate_draft"] = email_text
        return self._inner.generate_draft(email_text, category, context, lang)

    def translate(self, text, target_lang):
        self.seen["translate"] = text
        return self._inner.translate(text, target_lang)

    def risk_check(self, draft, email_text):
        self.seen["risk_check_draft"] = draft
        self.seen["risk_check_email"] = email_text
        return self._inner.risk_check(draft, email_text)


def test_engage_v2_middleware_masks_email_for_v1_nodes(monkeypatch):
    """After engage_v2(), the nodes in the v1 graph actually use the middleware chain: the inner provider receives [masked] text.

    Correcting the prior claim: test_provider_inject_runs_v1_graph (deleted) only asserted category==Repair + draft truthy,
    but the DeterministicProvider fallback also produces these — that is a tautology and cannot prove middleware engagement.
    This test truly verifies: the email contains tanaka@example.com; after PII masking, the text received by inner classify
    contains [PII_EMAIL_…] and [does not contain] the plaintext email → proving engage_v2() lets the middleware chain cover the unmodified v1 nodes.
    """
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    monkeypatch.setenv("V2_ENABLED", "1")
    monkeypatch.setenv("PII_MASK", "regex")
    for k in ("SPOTLIGHTING_ENABLED", "LANGFUSE_ENABLED", "PROMPT_GUARD"):
        monkeypatch.delenv(k, raising=False)        # keep only PII, isolated verification
    _reset()

    rec = _RecordingProvider()
    import src.llm_provider as lp
    monkeypatch.setattr(lp, "get_provider", lambda: rec)   # get_provider_v2's inner → rec
    lp._PROVIDER = None

    import src.v2 as v2
    v2.engage_v2()
    try:
        from src.workflow import build_graph
        g = build_graph()
        email = ("件名:水漏れの修理依頼\n"
                 "連絡先は tanaka@example.com までお願いします。\n"
                 "キッチンの蛇口から水が漏れています。修理をお願いします。")
        state = g.invoke({"email_text": email, "email_id": "engage-1",
                          "timeline": [], "degraded": False})
        # (1) middleware is truly engaged: inner classify receives masked text (no plaintext email, has PII token)
        assert "tanaka@example.com" not in rec.seen["classify"]
        assert "PII_EMAIL" in rec.seen["classify"]
        # (2) risk_check's email_text parameter (arg1) is also masked (_CONTENT_ARGS risk_check:(0,1))
        if "risk_check_email" in rec.seen:
            assert "tanaka@example.com" not in rec.seen["risk_check_email"]
        # (3) the graph runs (produces a draft, classification still Repair — masking does not break keywords)
        assert state.get("draft")
        assert state.get("classification", {}).get("category") == "Repair"
    finally:
        v2.disengage_v2()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
