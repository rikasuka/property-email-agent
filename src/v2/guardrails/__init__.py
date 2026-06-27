"""A2/A8 guardrail package: registry + chain of responsibility.

Targets v1 pain points: injection defense is a [single regex heuristic], and ASR
(bypass rate) is only 1.0 on 4 self-eval samples; ASR was never measured on a real
multilingual attack set; the BLOCK hard line (eval.run injection_recall <1.0 -> exit 1)
only runs on those 4 self-eval samples.

This package:
- registry.py    -- Guardrail Protocol + Verdict + GuardrailChain (chain of responsibility)
- regex_guard.py -- V1RegexGuard wraps v1 _INJECTION_RE (never deleted, single source of truth)

Design: registry + strategy. v1 regex is always registered (fallback); A8 PromptGuard2 (P1)
is attached later, auto-degrading back to regex if the model is unavailable. Multiple
guardrails coexist, with config switching and A/B, and v1 regex is never deleted.
"""
from .registry import (
    Guardrail,
    GuardrailChain,
    PassthroughGuard,
    Verdict,
    build_default_chain,
)
from .regex_guard import V1RegexGuard

__all__ = [
    "Guardrail",
    "GuardrailChain",
    "PassthroughGuard",
    "Verdict",
    "V1RegexGuard",
    "build_default_chain",
]
