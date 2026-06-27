"""P0-2:A5 PII masking layer — reversibility + no plaintext leakage + backend fallback tests.

Core invariants (principle: verify, don't treat doubts as conclusions):
1. round-trip: mask -> unmask is an exact inverse (same value reuses the same token).
2. Masked text contains no original PII plaintext (email/phone/card number).
3. When the LLM-returned draft contains tokens, demasking restores real names (human-facing reply has real names).
4. Backend fallback: if presidio cannot be installed -> auto-falls back to regex, no crash.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm_provider import LLMResult
from src.v2.middleware.base import MiddlewareProvider
from src.v2.middleware.pii import (
    PIIMaskMiddleware,
    RegexPIIDetector,
    _mask_text,
    _unmask_text,
)

# Four-language PII samples (en name/email/phone / ja name+honorific / zh / card number)
SAMPLE_EN = "Hi, I'm John Smith. Email john.doe@example.com, phone +1-415-555-1234. Card 4111 1111 1111 1111."
SAMPLE_JA = "田中太郎様、ご連絡ありがとうございます。確認お願いします。"


# ---------- Unit: detector ----------

def test_regex_detector_finds_structured_pii():
    d = RegexPIIDetector()
    hits = d.find(SAMPLE_EN)
    types = {t for _, _, t in hits}
    assert "EMAIL" in types
    assert "PHONE" in types or "CARD" in types        # at least catches phone or card number
    # matched spans do not overlap
    for i in range(len(hits) - 1):
        assert hits[i][1] <= hits[i + 1][0]


def test_regex_detector_jp_name_honorific():
    d = RegexPIIDetector()
    hits = d.find(SAMPLE_JA)
    assert any(t == "NAME" for _, _, t in hits), "JP 姓名+敬语应被识别为 NAME"


# ---------- Unit: round-trip reversibility ----------

def test_mask_unmask_roundtrip_exact():
    mw = PIIMaskMiddleware(backend="regex")
    args, kwargs, ctx = mw.mask("classify", (SAMPLE_EN,), {})
    masked = args[0]
    assert masked != SAMPLE_EN                         # indeed masked
    # plaintext PII not present in masked text
    assert "john.doe@example.com" not in masked
    assert "4111 1111 1111 1111" not in masked
    # demasking restores exactly
    assert _unmask_text(masked, ctx["vault"]) == SAMPLE_EN


def test_same_value_reuses_same_token():
    text = "Reach me at a@b.com or again a@b.com."
    mw = PIIMaskMiddleware(backend="regex")
    args, _, ctx = mw.mask("classify", (text,), {})
    vault = ctx["vault"]
    # same email generates only one token
    assert len(vault["by_token"]) == 1
    assert args[0].count(list(vault["by_token"].keys())[0]) == 2


# ---------- Integration: middleware chain end-to-end (using recorder fake provider) ----------

class _Recorder:
    """Fake LLMProvider: records received (masked) args and echoes tokens verbatim into the draft (simulating LLM echo)."""

    name = "recorder"

    def __init__(self):
        self.seen = []

    def classify(self, email_text):
        self.seen.append(("classify", email_text))
        return LLMResult(ok=True, degraded=False,
                         data={"category": "Repair", "confidence": 0.9, "reason": "ok"},
                         raw="r")

    def detect_language(self, email_text):
        self.seen.append(("detect_language", email_text))
        return LLMResult(ok=True, degraded=False, data={"language": "en", "confidence": 1.0}, raw="en")

    def generate_draft(self, email_text, category, context, lang):
        self.seen.append(("generate_draft", email_text))
        # simulate LLM echoing masked tokens (full [PII_...] appears in draft); a real LLM won't split a token in half.
        return LLMResult(ok=True, degraded=False,
                         data={"draft": f"Hello, {email_text}", "grounded": True},
                         raw="d")

    def translate(self, text, target_lang):
        self.seen.append(("translate", text))
        return LLMResult(ok=True, degraded=False, data={"translation": text, "target_lang": target_lang}, raw=text)

    def risk_check(self, draft, email_text):
        self.seen.append(("risk_check", draft, email_text))
        return LLMResult(ok=True, degraded=False,
                         data={"level": "Low", "reasons": [draft[:20]], "blocker": False}, raw="Low")


def test_middleware_masks_input_demasks_output():
    rec = _Recorder()
    mw = MiddlewareProvider(rec, [PIIMaskMiddleware(backend="regex")])
    r = mw.classify(SAMPLE_EN)
    # inner layer receives masked text (no plaintext email)
    seen_text = rec.seen[0][1]
    assert "john.doe@example.com" not in seen_text
    assert "[PII_EMAIL_" in seen_text
    # classify-returned data contains no PII (classification result never had any); demasking has no side effects
    assert r.data["category"] == "Repair"


def test_generate_draft_demask_restores_real_name():
    rec = _Recorder()
    mw = MiddlewareProvider(rec, [PIIMaskMiddleware(backend="regex")])
    r = mw.generate_draft(SAMPLE_EN, "Repair", [], "en")
    # draft should not retain tokens (already demasked to real name/real email)
    assert "[PII_" not in r.data["draft"]
    assert "john.doe@example.com" in r.data["draft"]   # echoed token restored to plaintext


# ---------- Fallback ----------

def test_presidio_backend_falls_back_to_regex_if_unavailable():
    # presidio likely not installed / no multilingual model — must not crash, and still mask structured PII
    mw = PIIMaskMiddleware(backend="presidio")
    args, _, ctx = mw.mask("classify", (SAMPLE_EN,), {})
    assert "john.doe@example.com" not in args[0]
    assert _unmask_text(args[0], ctx["vault"]) == SAMPLE_EN


def test_llm_backend_falls_back():
    mw = PIIMaskMiddleware(backend="llm")
    args, _, _ = mw.mask("classify", (SAMPLE_EN,), {})
    assert "john.doe@example.com" not in args[0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
