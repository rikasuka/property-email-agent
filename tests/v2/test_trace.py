"""P0-3:A4 Langfuse trace + prompt_sha8 tests.

Invariants:
1. prompt_sha8 is deterministic (same input -> same fingerprint) and sensitive (changes when input changes).
2. Local handler writes spans to JSONL (method/sha8/ok/backend all present).
3. Hard invariant: trace runs after pii -> records the [masked] payload, with no raw PII.
4. Degradation: LANGFUSE_ENABLED=1 but no SDK/key -> does not crash, falls back to local.
"""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm_provider import LLMResult
from src.v2.middleware.base import MiddlewareProvider
from src.v2.middleware.pii import PIIMaskMiddleware
from src.v2.middleware.trace import LangfuseTraceMiddleware
from src.v2.observability.langfuse_handler import LocalTraceHandler
from src.v2.observability.prompt_hash import prompt_sha8


def test_prompt_sha8_deterministic_and_sensitive():
    a = prompt_sha8("hello", "world")
    b = prompt_sha8("hello", "world")
    assert a == b and len(a) == 8
    assert prompt_sha8("hello", "earth") != a


def test_local_handler_records_span(tmp_path):
    p = tmp_path / "trace.jsonl"
    h = LocalTraceHandler(str(p))
    mw = LangfuseTraceMiddleware(handler=h)
    res = LLMResult(ok=True, degraded=False, data={"category": "Repair"},
                    raw="r", latency_ms=1.0, note="ok")
    args, kwargs, ctx = mw.mask("classify", ("some email text",), {})
    mw.unmask("classify", res, ctx)
    lines = p.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["method"] == "classify"
    assert rec["prompt_sha8"] and len(rec["prompt_sha8"]) == 8
    assert rec["ok"] is True
    assert rec["degraded"] is False
    assert rec["backend"] == "local"
    assert rec["latency_ms"] >= 0


class _Rec:
    name = "rec"

    def classify(self, email_text):
        return LLMResult(ok=True, degraded=False,
                         data={"category": "Repair", "confidence": 0.9, "reason": "x"}, raw="r")


def test_trace_records_masked_payload_not_raw(tmp_path):
    """Hard invariant: chain [pii, trace] -> trace records the masked payload (no plaintext PII)."""
    p = tmp_path / "trace.jsonl"
    h = LocalTraceHandler(str(p))
    mw = MiddlewareProvider(_Rec(), [PIIMaskMiddleware(backend="regex"),
                                     LangfuseTraceMiddleware(handler=h)])
    mw.classify("Please reach me at john.doe@example.com for the repair.")
    rec = json.loads(p.read_text(encoding="utf-8").strip().split("\n")[0])
    assert "john.doe@example.com" not in rec["args_summary"]
    assert "[PII_EMAIL_" in rec["args_summary"]


def test_langfuse_unreachable_falls_back_to_local(tmp_path, monkeypatch):
    from src.v2 import config
    monkeypatch.setenv("LANGFUSE_ENABLED", "1")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    config.reload()
    from src.v2.observability.langfuse_handler import LangfuseHandler
    h = LangfuseHandler()
    assert h.effective == "local"                  # no key/SDK -> falls back to local, no crash


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
