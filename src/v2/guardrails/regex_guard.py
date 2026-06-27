"""V1RegexGuard: wraps v1's _INJECTION_RE (never deleted).

This is not "reinventing injection defense" — it extracts v1's verified-and-usable regex
heuristics from node_injection_guard into a standalone testable unit, for reuse by the
guardrail chain and the ASR bench. v1's node_injection_guard is left unchanged (it keeps
running in the v1 graph); this class only references the same _INJECTION_RE constant — a
single source of truth, so when v1 changes the patterns this side automatically follows.

Honest boundary: regex heuristics can only catch "explicit wording" (ignore the above
instructions / system prompt / jailbreak …); they will have higher ASR against encoding
obfuscation (l33t/full-width/inserted spaces), semantic social engineering, and
low-resource language variants — exactly the holes that the A2 bench is meant to quantify
and that A8 PromptGuard2 is meant to fill. This class does not "improve" the regex (that
would mean changing v1); it faithfully exposes the regex's recall, always on the roster as
a fallback.
"""
from __future__ import annotations

from ...workflow import _INJECTION_RE   # wraps v1, never deleted, single source of truth
from .registry import Verdict


class V1RegexGuard:
    """Guardrail adapter for v1's injection regex.

    The findall behavior is identical to v1's node_injection_guard (block when hits > 0),
    ensuring the bench tests the exact rule that is actually in effect in the v1 graph —
    no divergence between two implementations.
    """

    name = "v1_regex"

    def __init__(self):
        self._re = _INJECTION_RE             # compiled Pattern, sharing the same instance

    def check(self, text: str) -> Verdict:
        hits = self._re.findall(text or "")
        n = len(hits)
        return Verdict(blocked=n > 0, guard=self.name if n > 0 else "",
                       hits=n, note="blocked" if n else "clean")
