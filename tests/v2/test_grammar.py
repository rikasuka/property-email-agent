"""P2 / A15 grammar backend (stub).

Invariants:
1. json_schema_to_outline: object -> "object{ ... }", enum -> "enum[...]", required marked with ?, empty -> "".
2. GrammarBackendProvider.available: no vLLM/SGLang on the host -> False (honest).
3. enforce: available False -> pass-through (does not pretend to constrain).
4. get_grammar_backend: GRAMMAR_BACKEND=off -> None; on but backend absent -> also None.

Honesty boundary (P2): this layer is a stub, off by default; real enforcement requires self-hosted vLLM/SGLang (future).
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2.provider_extensions.grammar import (GrammarBackendProvider,
                                                  get_grammar_backend,
                                                  json_schema_to_outline)


# ---------------- json_schema_to_outline ----------------

def test_outline_object_with_enum_and_required():
    schema = {
        "type": "object",
        "required": ["category"],
        "properties": {
            "category": {"type": "string", "enum": ["Repair", "Rent", "Other"]},
            "risk_level": {"type": "string", "enum": ["Low", "Medium", "High"]},
            "note": {"type": "string"},
        },
    }
    out = json_schema_to_outline(schema)
    assert out.startswith("object{") and out.endswith(" }")
    assert "category:enum[Repair,Rent,Other]" in out
    # note is optional -> marked with ?
    assert "note?:string" in out


def test_outline_string_enum():
    assert json_schema_to_outline({"type": "string", "enum": ["ja", "en"]}) == "enum[ja,en]"


def test_outline_plain_string():
    assert json_schema_to_outline({"type": "string"}) == "string"


def test_outline_empty_for_garbage():
    assert json_schema_to_outline({}) == ""            # object with no properties -> "object{  }"? see implementation
    assert json_schema_to_outline("not a dict") == ""


# ---------------- GrammarBackendProvider ----------------

def test_backend_unavailable_without_vllm():
    """No vLLM/SGLang on the host -> available False (honest stub)."""
    g = GrammarBackendProvider({"type": "object", "properties": {}})
    assert g.available is False


def test_enforce_passthrough_when_unavailable():
    g = GrammarBackendProvider()
    sentinel = object()
    assert g.enforce(sentinel) is sentinel             # pass-through, does not pretend to constrain


def test_outline_property_exposes_schema():
    g = GrammarBackendProvider({"type": "string", "enum": ["ja"]})
    assert g.outline == "enum[ja]"


# ---------------- get_grammar_backend switch ----------------

def test_get_backend_off_returns_none(monkeypatch):
    monkeypatch.setenv("GRAMMAR_BACKEND", "0")
    assert get_grammar_backend({"type": "object"}) is None


def test_get_backend_on_but_no_vllm_returns_none(monkeypatch):
    """on but backend absent -> also None (honest: enabled does not mean available)."""
    monkeypatch.setenv("GRAMMAR_BACKEND", "1")
    # no vllm/sglang on the host (if it happens to be installed, skip - non-destructive)
    if GrammarBackendProvider().available:
        pytest.skip("本机恰好有 vllm/sglang,跳过这条 stub 断言")
    assert get_grammar_backend({"type": "object"}) is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
