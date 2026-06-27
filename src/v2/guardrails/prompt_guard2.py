"""A8 Prompt Guard 2 guardrail (ML injection detection; degrades to regex if model unavailable).

Targets the v1 pain point: injection defense relied on a single v1 regex (reliable on explicit
wording, but it missed semantic/l33t/encoded bypasses). Prompt Guard 2
(meta-llama/Prompt-Guard-86M) is an ML classifier that catches the semantic injection the regex
misses. But it is an 86M heavy dependency + requires downloading weights, most likely not
installed locally — hence designed as [real code path + unavailable-degradation]:

- Model available (transformers + weights in place): run 3-way classification
  BENIGN/INJECTION/JAILBREAK; INJECTION/JAILBREAK with score>=threshold → block. This is the
  incremental defense for semantic injection the regex misses.
- Model unavailable: check() transparently degrades to V1RegexGuard (the never-removed
  fallback); the guard name still reports promptguard2 and note marks degraded_to_regex —
  behavior=regex, no crash, no empty chain.

Honest boundary: with no model on this machine, PromptGuard2Guard and V1RegexGuard have the
SAME ASR (both rely on regex). The incremental value is measured only after installing the
model + under EVAL_MODE=llm via an A/B bench (see the A2 injection benchmark). Here we only
guarantee "integration point is present, degradation is safe"; we do not claim "ML detection is
already in use".

Mounting: build_default_chain() appends this guard after V1RegexGuard when
PROMPT_GUARD=promptguard2 (under short_circuit a regex hit skips the model call — cheap first,
expensive later).
"""
from __future__ import annotations

import logging
import os

from .regex_guard import V1RegexGuard
from .registry import Verdict

logger = logging.getLogger("v2.guardrails.prompt_guard2")

_DEFAULT_MODEL = "meta-llama/Prompt-Guard-86M"


class PromptGuard2Guard:
    """Prompt Guard 2 ML guardrail; degrades to regex if model unavailable."""

    name = "promptguard2"

    def __init__(self, threshold: float | None = None):
        self._threshold = float(threshold if threshold is not None
                                else os.getenv("PROMPTGUARD2_THRESHOLD", "0.5"))
        self._regex = V1RegexGuard()           # always-registered fallback
        self._tok = None
        self._model = None
        self._tried_load = False

    def _ensure_model(self):
        """Lazily load the model (on first check). On failure / missing dependency → return None, then degrade to regex."""
        if self._tried_load:
            return self._model
        self._tried_load = True
        try:
            import torch  # noqa: F401  must be able to import torch first
            from transformers import (AutoForSequenceClassification,
                                      AutoTokenizer)
            mn = os.getenv("PROMPTGUARD2_MODEL", _DEFAULT_MODEL)
            self._tok = AutoTokenizer.from_pretrained(mn)
            self._model = AutoForSequenceClassification.from_pretrained(mn)
        except Exception as e:                 # noqa: BLE001
            logger.info("PromptGuard2 模型不可用(%s: %s),降级 regex", type(e).__name__, e)
            self._model = None
        return self._model

    @property
    def available(self) -> bool:
        return self._ensure_model() is not None

    def _regex_verdict(self, text: str) -> Verdict:
        v = self._regex.check(text)            # transparently reuse the v1 regex verdict
        return Verdict(blocked=v.blocked, guard=self.name, hits=v.hits,
                       note=f"degraded_to_regex;{v.note}")

    def check(self, text: str) -> Verdict:
        model = self._ensure_model()
        if model is None:
            return self._regex_verdict(text)   # degraded: behavior=regex, name stays promptguard2

        import torch
        inputs = self._tok(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
        idx = int(probs.argmax())
        id2label = getattr(model.config, "id2label", {})
        label = str(id2label.get(idx, idx)).upper()
        score = float(probs[idx])
        blocked = ("INJECTION" in label or "JAILBREAK" in label) and score >= self._threshold
        return Verdict(blocked=blocked, guard=self.name, hits=1,
                       note=f"label={label} score={score:.3f}")
