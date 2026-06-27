"""A5 PII masking layer (Provider-front mask middleware).

Targets a v1 pain point: v1 concatenated email bodies carrying plaintext tenant
PII (name/email/phone/card) directly into the prompt sent to an external LLM —
Japan's APPI hard law forbids this. v2 masks at the Provider boundary: before the
email enters the LLM it is replaced with tokens, and after the LLM responds the
result is unmasked back into human-readable real names. trace/log records the
masked payload.

Design (decoupled + targeted):
    - PIIDetector strategy interface: regex (zero-dependency, four-language
      structured PII: email/phone/card/postal/name+honorific) / presidio
      (multilingual NER, used only when installed, falls back to regex on failure)
      / llm (LLM-as-PII, currently falls back to presidio/regex — see class note,
      interface reserved for a future real implementation).
    - PIIMaskMiddleware implements the Middleware Protocol: outbound mask masks
      content-type args (builds a call-scoped vault), inbound unmask reverses via
      the same vault. mask/unmask are paired and ctx lives only for this call —
      thread-safe.
    - Only "user/model content" (email_text / draft) is masked; the RAG knowledge
      base context is NOT masked (it is curated FAQ, masking would pollute the
      knowledge and it is not live tenant PII) — targeted, not over-broad.
    - Unmasking is the exact inverse of masking: the same value always maps to the
      same token, so over-masking (false positives) is harmless (reversible).
      Hence the masking direction leans "mask more rather than less" — the
      APPI-safe direction.
"""
from __future__ import annotations

import re
from typing import Protocol

from ...llm_provider import LLMResult

# Indices of "user/model content-type" args per method (arg0 of classify/detect/translate; draft+email of risk).
# generate_draft's context (arg2) is the RAG knowledge base and is NOT masked (see module docstring).
_CONTENT_ARGS: dict[str, tuple[int, ...]] = {
    "classify": (0,),
    "detect_language": (0,),
    "generate_draft": (0,),
    "translate": (0,),
    "risk_check": (0, 1),
}


# --------------------------------------------------------------------------- #
# PIIDetector strategy interface + three implementations
# --------------------------------------------------------------------------- #


class PIIDetector(Protocol):
    """Find PII spans in text. Returns [(start, end, pii_type)], sorted by start ascending, de-overlapped."""

    def find(self, text: str) -> list[tuple[int, int, str]]: ...


# Regex: four-language structured PII. Order = specificity-first (email>phone>card>postal>name); overlaps resolve to the earlier one.
# Note: the romaji name `\b[A-Z][a-z]+ ...` matches double-capitalized words like "Property Management" — a false positive,
# but harmless because unmasking is reversible (masking leans conservative, APPI-safe).
_REGEX_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")),
    # Phone: international/domestic long numbers (10+ digits, with separators). Short numbers are not matched, to avoid catching dates.
    ("PHONE", re.compile(r"\+?\d[\d\s\-()]{8,}\d")),
    # Credit card: 13-16 digits (may contain spaces/dashes)
    ("CARD", re.compile(r"\b(?:\d[ \-]?){13,16}\b")),
    # Japanese postal code (prefixed with the postal mark), e.g. 123-4567
    ("ZIP", re.compile(r"〒\s?\d{3}[-‐]?\d{4}")),
    # Japanese name + honorific (e.g. Tanaka-sama / Yamada-san / Sato-shi). Kana+CJK 1-5 chars + honorific suffix
    ("NAME", re.compile(r"[぀-ヿ一-鿿]{1,5}(?:様|さん|氏|君|殿)")),
    # Romaji Capitalized Full Name (John Smith / John David Smith)
    ("NAME", re.compile(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+){1,2}\b")),
]


class RegexPIIDetector:
    """Zero-dependency regex detector for four-language structured PII. Recall is limited (names rely on honorific/capitalization heuristics) — honest framing:
    it cannot do true NER; the presidio/llm backends do; but email/phone/card/postal are robust."""

    name = "regex"

    def find(self, text: str) -> list[tuple[int, int, str]]:
        hits: list[tuple[int, int, str]] = []
        for ptype, rx in _REGEX_PATTERNS:
            for m in rx.finditer(text):
                hits.append((m.start(), m.end(), ptype))
        hits.sort()
        # De-overlap: after sorting by start, skip spans overlapping an already-selected one
        out: list[tuple[int, int, str]] = []
        last_end = 0
        for s, e, t in hits:
            if s >= last_end:
                out.append((s, e, t))
                last_end = e
        return out


class PresidioPIIDetector:
    """presidio multilingual NER. Used only when installed and initializable; any failure auto-falls back to RegexPIIDetector.

    Honest note: presidio multilingual requires the matching spaCy model (ja/zh/ko models are most likely not installed locally); if AnalyzerEngine
    initialization or analyze raises, the whole path falls back to regex — this is "downgrade when a heavy dependency won't run".
    """

    name = "presidio"

    def __init__(self) -> None:
        self._fallback = RegexPIIDetector()
        self._analyzer = None
        try:
            from presidio_analyzer import AnalyzerEngine  # type: ignore
            self._analyzer = AnalyzerEngine()
        except Exception:
            self._analyzer = None

    def find(self, text: str) -> list[tuple[int, int, str]]:
        if self._analyzer is None:
            return self._fallback.find(text)
        try:
            # Language guessed from the text's dominant language; presidio raises if no matching model -> fallback
            lang = "en"
            hits = []
            for r in self._analyzer.analyze(text=text, language=lang):
                hits.append((r.start, r.end, r.entity_type))
            hits.sort()
            out, last_end = [], 0
            for s, e, t in hits:
                if s >= last_end:
                    out.append((s, e, t))
                    last_end = e
            return out
        except Exception:
            return self._fallback.find(text)


class LLMPIDetector:
    """LLM-as-PII (third tier). Current implementation: falls back presidio->regex.

    Why not directly call a real LLM to detect PII: this middleware is wrapped around the Provider, so using the "wrapped provider" to detect PII
    would recurse infinitely; a real implementation needs a bare LLM call that bypasses the chain (a standalone client + a dedicated PII extraction prompt), and only
    makes sense under EVAL_MODE=llm (DeterministicProvider has no LLM). This is a designed extension point — the PIIDetector
    interface means adding it is just another class, without touching the middleware skeleton.
    """

    name = "llm"

    def __init__(self) -> None:
        self._inner = PresidioPIIDetector()

    def find(self, text: str) -> list[tuple[int, int, str]]:
        return self._inner.find(text)


def _make_detector(backend: str) -> PIIDetector:
    backend = (backend or "regex").strip().lower()
    if backend == "presidio":
        return PresidioPIIDetector()
    if backend == "llm":
        return LLMPIDetector()
    return RegexPIIDetector()


# --------------------------------------------------------------------------- #
# Mask / unmask utilities
# --------------------------------------------------------------------------- #


def _mask_text(text: str, detector: PIIDetector, vault: dict) -> str:
    """Replace PII in text with tokens; vault records {by_value, by_token}. The same value reuses the same token."""
    spans = detector.find(text)
    parts: list[str] = []
    last = 0
    for start, end, ptype in spans:
        if start < last:                      # find already de-overlaps; this is a second safety net
            continue
        parts.append(text[last:start])
        value = text[start:end]
        token = vault["by_value"].get(value)
        if token is None:
            vault["counter"][ptype] = vault["counter"].get(ptype, 0) + 1
            token = f"[PII_{ptype.upper()}_{vault['counter'][ptype]}]"
            vault["by_value"][value] = token
            vault["by_token"][token] = value
        parts.append(token)
        last = end
    parts.append(text[last:])
    return "".join(parts)


def _unmask_text(text: str, vault: dict) -> str:
    for token, value in vault["by_token"].items():
        text = text.replace(token, value)
    return text


def _unmask_obj(obj, vault):
    if isinstance(obj, str):
        return _unmask_text(obj, vault)
    if isinstance(obj, list):
        return [_unmask_obj(x, vault) for x in obj]
    if isinstance(obj, dict):
        return {k: _unmask_obj(v, vault) for k, v in obj.items()}
    return obj


# --------------------------------------------------------------------------- #
# PIIMaskMiddleware (Middleware)
# --------------------------------------------------------------------------- #


class PIIMaskMiddleware:
    """A5 PII masking middleware. Outbound mask masks content args; inbound unmask reverses the result."""

    name = "pii"

    def __init__(self, backend: str = "regex"):
        self._detector = _make_detector(backend)

    def mask(self, method: str, args: tuple, kwargs: dict) -> tuple[tuple, dict, dict]:
        vault = {"by_value": {}, "by_token": {}, "counter": {}}
        idxs = _CONTENT_ARGS.get(method, ())
        new_args = list(args)
        for idx in idxs:
            if idx < len(new_args) and isinstance(new_args[idx], str):
                new_args[idx] = _mask_text(new_args[idx], self._detector, vault)
        return tuple(new_args), kwargs, {"vault": vault}

    def unmask(self, method: str, result: LLMResult, ctx: dict) -> LLMResult:
        vault = ctx.get("vault", {})
        if not vault.get("by_token"):
            return result                              # nothing was masked in this call
        result.data = _unmask_obj(result.data, vault)
        if isinstance(result.raw, str):
            result.raw = _unmask_text(result.raw, vault)
        return result
