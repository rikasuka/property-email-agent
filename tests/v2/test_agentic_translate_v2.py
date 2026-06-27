"""node_translate_v2 tests — the v2-side fix for v1 BUG#3 (DeepSeek translate flakiness).

Why these tests exist (core principle: verify, don't store doubt as conclusions):
- JA source MUST skip the LLM entirely (v1 called translate even for JA, wasting a call + setting a
  misleading degraded flag). Assert build_chat_model is never invoked on the JA path.
- non-JA source MUST translate via PLAIN-TEXT invoke (not structured output), with mask->translate->unmask
  governance matching v1's governed translate. Assert the model sees MASKED PII and the result is UNMASKED.
- no key / model failure -> deterministic passthrough, never raises (graph-safety).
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


def _setup(monkeypatch, **extra_env):
    for k in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    monkeypatch.setenv("V2_ENABLED", "1")
    for k, v in extra_env.items():
        monkeypatch.setenv(k, str(v))
    _reset()


# --------------------------------------------------------------------------- #
# JA source: skip the LLM entirely
# --------------------------------------------------------------------------- #


def test_ja_source_skips_llm_call(monkeypatch):
    """JA source -> draft_ja = draft, degraded False, and build_chat_model is NEVER called."""
    _setup(monkeypatch)
    import src.v2.agentic.nodes as nodes_mod

    def _must_not_call():
        raise AssertionError("build_chat_model must not be called for JA source")

    monkeypatch.setattr(nodes_mod, "build_chat_model", _must_not_call)
    draft = "水漏れの件、管理センターへご連絡ください。"
    state = {"language": {"language": "ja"}, "draft": draft,
             "email_text": "蛇口から水が漏れています", "timeline": []}
    out = nodes_mod.node_translate_v2(dict(state))
    assert out["draft_ja"] == draft                  # JA draft passed through unchanged
    assert out["email_ja"] == "(原文为日语)"
    assert out["degraded"] is False                  # no false degraded flag (the v1 cosmetic bug)


# --------------------------------------------------------------------------- #
# non-JA source: plain-text translate with mask -> translate -> unmask
# --------------------------------------------------------------------------- #


class _FakeModel:
    """Records the payload the LLM received; returns a translation that echoes it (preserves any token)."""

    def __init__(self):
        self.seen = []

    def invoke(self, messages):
        payload = messages[-1]["content"]
        self.seen.append(payload)
        return type("Resp", (), {"content": f"【JA訳】{payload}"})()


def test_nonja_masks_then_unmasks(monkeypatch):
    """non-JA + PII_MASK=regex: model sees MASKED PII; the returned translation is UNMASKED back."""
    _setup(monkeypatch, PII_MASK="regex")
    import src.v2.agentic.nodes as nodes_mod

    fake = _FakeModel()
    monkeypatch.setattr(nodes_mod, "build_chat_model", lambda: fake)

    # email address is caught by RegexPIIDetector.EMAIL -> [PII_EMAIL_1]
    draft = "Please fix the leak, reply to tenant@example.com."
    state = {"language": {"language": "en"}, "draft": draft,
             "email_text": "faucet leak at home", "timeline": []}
    out = nodes_mod.node_translate_v2(dict(state))

    assert fake.seen, "model was not invoked"
    assert "[PII_EMAIL_1]" in fake.seen[1]            # draft payload masked BEFORE reaching the model
    assert "tenant@example.com" not in fake.seen[1]   # raw PII never left to the LLM
    assert "tenant@example.com" in out["draft_ja"]    # unmask restored the real address in the translation
    assert "[PII_EMAIL_1]" not in out["draft_ja"]     # token fully reversed
    assert out["degraded"] is False


def test_nonja_no_key_deterministic(monkeypatch):
    """non-JA + no key -> deterministic passthrough, degraded True (honest, no real translation)."""
    _setup(monkeypatch)                               # FORCE_DETERMINISTIC=1, no key
    import src.v2.agentic.nodes as nodes_mod
    from src.v2.agentic.llm import build_chat_model
    assert build_chat_model() is None                 # sanity: no model available

    state = {"language": {"language": "en"}, "draft": "Please contact the center.",
             "email_text": "faucet leak", "timeline": []}
    out = nodes_mod.node_translate_v2(dict(state))
    assert out["draft_ja"].startswith("[deterministic]")
    assert out["degraded"] is True


def test_translate_plain_failure_passthrough(monkeypatch):
    """A model.invoke() failure -> _v2_translate_plain returns deterministic passthrough, never raises."""

    class _BoomModel:
        def invoke(self, messages):
            raise RuntimeError("simulated deepseek outage")

    _setup(monkeypatch, PII_MASK="regex")
    import src.v2.agentic.nodes as nodes_mod
    monkeypatch.setattr(nodes_mod, "build_chat_model", lambda: _BoomModel())

    state = {"language": {"language": "en"}, "draft": "Please fix the leak.",
             "email_text": "faucet leak", "timeline": []}
    out = nodes_mod.node_translate_v2(dict(state))    # must NOT raise
    assert out["draft_ja"].startswith("[deterministic]")


# --------------------------------------------------------------------------- #
# integration: the adaptive graph uses node_translate_v2 (JA email -> skip, no false degraded)
# --------------------------------------------------------------------------- #


def test_adaptive_graph_uses_translate_v2_ja_skip(monkeypatch):
    """End-to-end: a JA email through the adaptive graph hits node_translate_v2's JA-skip
    (timeline note mentions the v2 skip), and translate never sets degraded."""
    _setup(monkeypatch, AGENTIC_RAG="adaptive", AGENTIC_RAG_HALLUCINATION_CHECK="1")
    from src.v2.agentic.adaptive import build_graph_v2_adaptive, adaptive_recursion_limit

    ja = "件名:水漏れの修理依頼\nキッチンの蛇口から水が漏れています。修理をお願いします。"
    g = build_graph_v2_adaptive()
    state = g.invoke({"email_text": ja, "email_id": "ja-xlate", "timeline": [], "degraded": False},
                     config={"recursion_limit": adaptive_recursion_limit()})
    notes = [t.get("note", "") for t in state.get("timeline", []) if t.get("step") == "translate_draft_to_ja"]
    assert notes and "v2" in notes[-1]               # node_translate_v2 ran (not v1 node_translate)
    assert state.get("draft_ja") == state.get("draft")  # JA draft passed through


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
