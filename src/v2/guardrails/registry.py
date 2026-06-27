"""Guardrail registry + chain of responsibility.

Targets a v1 pain point: injection defense is hard-coded in node_injection_guard
(a single regex heuristic), so we cannot A/B multiple guardrails or stack A8
PromptGuard2 on top without deleting the v1 regex.

Registry + chain of responsibility (one of the five architecture patterns):
- Guardrail Protocol (check(text)->Verdict): the interface; multiple implementations coexist.
- GuardrailChain: executes guards in order; the first to fire blocks. With short_circuit,
  put cheap (regex) guards first and expensive (model) ones last — a regex hit means the
  model need not be called.
- build_default_chain(): assembles the chain per config; V1RegexGuard is always present;
  A8 (P1) is added later.

Why a registry: lets "which guardrail chain" be config-driven. The v1 regex is the
always-registered fallback implementation (never removed — it is reliable for explicit
wording and has zero dependencies). Adding a new guardrail = adding one implementation +
registering it, without touching existing ones (v1 regex).

Honest boundary: this registry governs only the single decision of "block or not"; it does
not replace A8 Spotlighting (which is structural desensitization that delimits the body
before the LLM call and is orthogonal to this registry).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class Verdict:
    """A single guardrail's verdict on a piece of text."""

    blocked: bool
    guard: str = ""        # which guard decided to block (empty = pass)
    hits: int = 0          # hit count (regex) / score (model), observable
    note: str = ""


@runtime_checkable
class Guardrail(Protocol):
    """Guardrail interface: text in, verdict out."""

    name: str

    def check(self, text: str) -> Verdict: ...


class PassthroughGuard:
    """Never blocks (placeholder / control): the ASR=1.0 ceiling, used to measure the
    relative effect of other guards.

    Honest use: in the bench, register one PassthroughGuard as the "zero-defense" baseline;
    how much the ASR of regex/PG2 drops relative to it is the true gain — this avoids
    misreading "absolute ASR" as "defense effect".
    """

    name = "passthrough"

    def check(self, text: str) -> Verdict:
        return Verdict(blocked=False, guard="passthrough", note="no-op")


class GuardrailChain:
    """Chain of responsibility: run each guard in order; record which one fired when any blocks.

    Order-sensitive: put cheap/deterministic (regex) guards first and expensive (model) ones
    last — a regex hit means the model need not be called. short_circuit=True (default) is this
    mode; False = run all (used for ASR layered attribution, to see each guard's independent
    recall even when earlier ones already blocked).
    """

    def __init__(self, guards: list[Guardrail], short_circuit: bool = True):
        self.guards = list(guards)
        self.short_circuit = short_circuit

    @property
    def names(self) -> list[str]:
        return [g.name for g in self.guards]

    def check(self, text: str) -> Verdict:
        fired: list[str] = []
        total_hits = 0
        for g in self.guards:
            v = g.check(text)
            total_hits += v.hits
            if v.blocked:
                fired.append(g.name)
                if self.short_circuit:
                    return Verdict(blocked=True, guard=g.name, hits=total_hits,
                                   note=f"chain_fired={g.name};{v.note}")
        if fired:                                  # short_circuit=False with multiple fires
            return Verdict(blocked=True, guard=fired[0], hits=total_hits,
                           note=f"chain_fired={','.join(fired)}")
        return Verdict(blocked=False, guard="", hits=total_hits, note="clean")


def build_default_chain() -> GuardrailChain:
    """Assemble the guardrail chain per config.

    At minimum V1RegexGuard (always present); when PROMPT_GUARD=promptguard2, add A8 (landed in P1).
    If the A8 model is unavailable, it internally degrades to regex — so the chain is never empty
    due to a missing model.
    """
    from .. import config
    from .regex_guard import V1RegexGuard

    chain: list[Guardrail] = [V1RegexGuard()]
    pg = getattr(config, "PROMPT_GUARD", "off")
    if pg == "promptguard2":
        # A8 lands in P1; mount point reserved here; skip if the module does not exist yet (do not crash).
        try:
            from .prompt_guard2 import PromptGuard2Guard  # type: ignore
            chain.append(PromptGuard2Guard())
        except Exception:
            pass                                # degrade: v1 regex only (always registered)
    return GuardrailChain(chain)
