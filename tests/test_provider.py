"""Minimal smoke test: verify the LLM abstraction layer and fallback chain (no OpenAI, no network required).

Run: python -m pytest tests/ -v
  or: python tests/test_provider.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_deterministic_classify():
    from src.llm_provider import DeterministicProvider
    p = DeterministicProvider()
    r = p.classify("厨房漏水,需要维修")
    assert r.ok and not r.degraded
    assert r.data["category"] == "Repair"
    assert r.data["confidence"] >= 0.6
    print("PASS: deterministic classify ->", r.data["category"])


def test_deterministic_language():
    from src.llm_provider import DeterministicProvider
    p = DeterministicProvider()
    cases = {
        "厨房漏水": "zh",
        "kitchen leak repair": "en",
        "キッチン漏水": "ja",
        "주방 누수": "ko",
    }
    for text, expected in cases.items():
        r = p.detect_language(text)
        assert r.data["language"] == expected, f"{text} -> {r.data['language']} != {expected}"
    print("PASS: language detection (zh/en/ja/ko)")


def test_deterministic_risk_high():
    from src.llm_provider import DeterministicProvider
    p = DeterministicProvider()
    r = p.risk_check("我们会全额补偿您的损失并解约", "客户要求补偿")
    assert r.data["level"] == "High"
    assert r.data["blocker"] is True
    print("PASS: risk High on 补偿/解约")


def test_fallback_when_no_key():
    """When no key is set, get_provider should return DeterministicProvider."""
    old = os.environ.pop("OPENAI_API_KEY", None)
    os.environ.pop("FORCE_DETERMINISTIC", None)
    try:
        from src.llm_provider import get_provider
        p = get_provider()
        assert getattr(p, "name", "") == "deterministic"
        print("PASS: fallback to deterministic when no key")
    finally:
        if old:
            os.environ["OPENAI_API_KEY"] = old


def test_cached_responses_exist():
    from src.cached_responses import DEMO_EMAILS, get_cached_response
    assert len(DEMO_EMAILS) == 3
    high_found = False
    for e in DEMO_EMAILS:
        c = get_cached_response(e["id"])
        assert c is not None, f"no cache for {e['id']}"
        if c["risk"]["level"] == "High":
            high_found = True
    assert high_found, "should have one High-risk email"
    print("PASS: 3 cached demo emails incl. 1 High-risk")


if __name__ == "__main__":
    test_deterministic_classify()
    test_deterministic_language()
    test_deterministic_risk_high()
    test_fallback_when_no_key()
    test_cached_responses_exist()
    print("\nAll smoke tests passed.")
