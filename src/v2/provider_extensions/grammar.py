"""A15 grammar backend (future item / P2 stub).

Rationale: v1 provider output relies on [post-processing regex/keywords] to enforce structure
(classification, risk level), NOT [generation-time] constraints. To truly guarantee the output
is valid JSON / enum / schema, you must constrain logits at [decode time] via grammar (GBNF) or
response_format. Only [self-hosted vLLM / SGLang] can do this (they expose grammar/logit
processor interfaces); the response_format of closed-source APIs only covers JSON mode and is
not generic.

═══════════════════════════════════════════════════════════════════════════════
[Honest boundary (P2 stub, must be stated clearly)]
  - This layer defaults to GRAMMAR_BACKEND=off -> get_grammar_backend() returns None (= v1, unconstrained).
  - available is True only when a [self-hosted backend] is detected (vllm/sglang); no local vLLM
    -> always False, and enforce() degrades to passthrough. It does NOT pretend the output is constrained.
  - Real landing requires: (1) a self-hosted vLLM/SGLang endpoint; (2) a .gbnf or JSON-schema-to-
    grammar converter; (3) the provider switching to calls that carry a grammar parameter. That is a
    future engineering item; this layer only wires up the interface plus a [real] schema->outline
    conversion (so the stub is not dead code).
═══════════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import json

from .. import config


def json_schema_to_outline(schema: dict) -> str:
    """Convert a [minimal] JSON schema into a grammar outline string (readable, verifiable).

    Only handles the type/enum/required layer (enough to demonstrate the schema->constraint
    loop); converting complex schemas to real GBNF is future work. Returns e.g.:
        object{ category:enum[Repair,Rent,Other]; risk_level:enum[Low,Medium,High]; }
    """
    if not isinstance(schema, dict) or not schema:
        return ""
    t = schema.get("type")
    if t == "object" or (t is None and "properties" in schema):
        props = schema.get("properties") or {}
        req = set(schema.get("required") or [])
        parts = []
        for name, sub in props.items():
            sub_t = (sub or {}).get("type", "any")
            enum = (sub or {}).get("enum")
            if enum:
                parts.append(f"{name}:enum[{','.join(map(str, enum))}]")
            else:
                mark = name if name in req else f"{name}?"
                parts.append(f"{mark}:{sub_t}")
        return "object{ " + "; ".join(parts) + " }"
    if t == "string":
        enum = schema.get("enum")
        return f"enum[{','.join(map(str, enum))}]" if enum else "string"
    return t


class GrammarBackendProvider:
    """Grammar backend provider extension: when available is False it passes through (= unconstrained).

    Future: when available is True, the wrapping provider attaches a grammar parameter on
    generate/risk calls.
    """

    name = "grammar"

    def __init__(self, schema: dict | None = None) -> None:
        self._schema = schema or {}
        self._available = self._detect_backend()

    @staticmethod
    def _detect_backend() -> bool:
        """Detect a self-hosted backend. No local vLLM/SGLang -> False."""
        try:
            import importlib
            return importlib.util.find_spec("vllm") is not None \
                or importlib.util.find_spec("sglang") is not None
        except Exception:
            return False

    @property
    def available(self) -> bool:
        return self._available

    @property
    def outline(self) -> str:
        return json_schema_to_outline(self._schema)

    def enforce(self, result):
        """Constrain output. available False -> passthrough (honest: does not pretend to constrain)."""
        if not self._available:
            return result
        # Future: post-validate/trim the grammar-constrained result here; P2 only wires the hook
        return result


def get_grammar_backend(schema: dict | None = None):
    """GRAMMAR_BACKEND=on and backend available -> GrammarBackendProvider; otherwise None (= v1)."""
    config.reload()
    if not config.GRAMMAR_BACKEND:
        return None
    g = GrammarBackendProvider(schema)
    return g if g.available else None     # enabled but backend absent -> also None (honest: does not pretend to be available)
