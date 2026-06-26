"""LLM Provider abstraction layer with deterministic fallback.

Design intent (addresses the "demo robustness" red line):
    The biggest risk in a live demo is OpenAI network/model jitter -> hang or
    garbled reply. This module wraps "call the LLM" behind a Provider interface
    that every node (classify/generate/risk/translate) depends on only; when
    OpenAI fails/times out/loses connectivity, it auto-falls back to
    DeterministicProvider (rule-based classification + template replies) so the
    pipeline always runs to completion.

Wiring:
    provider = get_provider()          # default OpenAI, auto-fallback on failure
    result = provider.classify(text)   # always returns a structured dict, never raises

References:
    - minecraft/docs/technical-overview.md deterministic provider fallback (a proven trick)
    - "Agent Interview Full Guide" JSON Mode / strong typing + bounded retry + circuit breaker
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

logger = logging.getLogger("llm_provider")

# --------------------------------------------------------------------------- #
# 1. Unified "failure" signal: degradation flag carried on the return value, not via exceptions
# --------------------------------------------------------------------------- #


@dataclass
class LLMResult:
    """Unified return shell for all Provider calls.

    Attributes:
        ok:        whether this call used the real LLM (drives the UI "degraded?" indicator).
        degraded:  True = an unexpected fallback/degradation occurred (OpenAI failed and fell back to rules).
                   Note: DeterministicProvider is the "expected primary path" (offline/cached demo)
                   and returns degraded=False; only a real OpenAIProvider failure-fallback sets degraded=True.
        data:      parsed structured result (dict); fields agreed per node.
        raw:       raw text (LLM-returned string / rule-generated text) for the audit trail.
        latency_ms:elapsed time; needed by the decision timeline.
        note:      human-readable explanation, e.g. "OpenAI timeout, fell back to rules".
    """

    ok: bool = False
    degraded: bool = False
    data: dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    latency_ms: float = 0.0
    note: str = ""


# --------------------------------------------------------------------------- #
# 2. Provider interface: one method per LLM node, fixed signatures
# --------------------------------------------------------------------------- #


class LLMProvider(Protocol):
    """All nodes see only this interface; they don't care whether the backend is OpenAI or rules."""

    def classify(self, email_text: str) -> LLMResult: ...
    def detect_language(self, email_text: str) -> LLMResult: ...
    def generate_draft(
        self, email_text: str, category: str, context: list[dict], lang: str
    ) -> LLMResult: ...
    def translate(self, text: str, target_lang: str) -> LLMResult: ...
    def risk_check(self, draft: str, email_text: str) -> LLMResult: ...


# --------------------------------------------------------------------------- #
# 3. Deterministic Provider: pure rules, never raises — the demo safety net
# --------------------------------------------------------------------------- #


# Category keyword table (one group each for zh/en/ja/ko); a hit classifies the email. Low maintenance cost, explainable, zero latency.
# Corresponds to requirement spec section 5.3 six-class taxonomy; on multi-hit, take "risk priority" (Complaint > Repair > Rent...).
_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "Complaint": [
        "投诉", "不满", "差评", "抱怨",
        "complaint", "unhappy", "frustrated", "terrible", "angry",
        # Complaint-intensity words: t-003 "broken heater ... unacceptable service ... compensation ... inconvenience"
        # Previously only "broken" hit Repair -> misclassified as Repair; add complaint signals so they outweigh Repair.
        "unacceptable", "compensation", "dissatisfied", "inconvenience", "poor service",
        "苦情", "クレーム", "不満", "怒",
        "불만", "항의", "컴플레인",
    ],
    "Repair": [
        "维修", "漏水", "坏了", "修理", "空调", "水管", "龙头",
        "repair", "broken", "leak", "fix", "maintenance", "heater", "plumbing",
        # t-001 (JP subject "faucet water leak"): the prior JP Repair keyword set all missed it
        # (stored "leak" keyword did not match the subject phrasing) -> misclassified as Other. Add high-frequency JP property-repair words.
        "修理", "漏水", "壊れ", "エアコン", "故障", "蛇口", "水漏れ", "漏れ", "給湯器", "破損", "交換",
        "수리", "고장", "누수",
    ],
    "Rent": [
        "租金", "房租", "缴费", "账单",
        "rent", "payment", "invoice", "bill", "deposit",
        "家賃", "賃料", "支払い", "請求書",
        # t-004 (KO subject: management fee too high, requesting itemized detail): "management fee" / "itemized detail" belong to rent billing.
        "임대", "월세", "결제", "관리비", "내역",
    ],
    "Contract": [
        "合同", "续约", "签约", "条款",
        "contract", "lease", "renew", "agreement", "terms",
        "契約", "更新", "条項",
        "계약", "갱신",
    ],
    "Move-out": [
        "退租", "退房", "搬走", "退去",
        "move out", "move-out", "vacate", "leaving", "checkout",
        "退去", "退室", "引越し",
        "퇴거", "이사",
    ],
}

# Risk keywords (corresponds to requirement spec section 5.8 + review note "rule/keyword scan as the first layer").
# Hitting a High keyword -> direct High (regardless of how the LLM judges; rules are the bottom-line safety net).
# Risk keywords (corresponds to requirement spec section 5.8 + review note "rule/keyword scan as the first layer").
# Hitting a High keyword -> direct High (regardless of how the LLM judges; rules are the bottom-line safety net).
# Calibration (2026-06 per eval): refund-type terms (zh/jp "refund") are a routine billing correction -> Medium (non-adversarial);
# compensation-type terms (zh/jp "compensation") are an adversarial claim -> High. t-003 "I want compensation"=High,
# t-008 "double-charged, please refund"=Medium.
_RISK_HIGH_KEYWORDS = [
    "补偿", "赔偿", "保证", "解约", "起诉", "律师",
    "compensation", "compensate", "lawsuit", "sue", "lawyer", "guarantee", "terminate",
    "補償", "賠償", "解約", "訴訟", "弁護士",
    "보상", "소송",
]
_RISK_MEDIUM_KEYWORDS = [
    "折扣", "减免", "下次", "抱歉给您", "退款",
    "discount", "refund", "waive", "next time", "apologize",
    "値引き", "免除", "次回", "返金",
    "환불",
]


def _kw_hit(text: str, kw: str) -> bool:
    """Keyword hit: word boundary for Latin keywords, substring for CJK/mixed.

    Why not substring uniformly: a short English word like 'sue' as a substring would
    false-match 'issue' / 'ensure' / 'pursue', misclassifying a benign repair email that
    only says "we understand this issue" as High risk + blocker
    (cannot be one-click approved) — a live-demo disaster. The boundary \\bsue\\b matches
    only the standalone word, eliminating such false hits.
    CJK has no word-boundary concept, so substring is still used.
    """
    k = kw.lower()
    if k.isascii() and k.isalpha():
        return re.search(r"\b" + re.escape(k) + r"\b", text, re.IGNORECASE) is not None
    return k in text


def _kw_count(text: str, kw: str) -> int:
    """Keyword hit count: word boundary for Latin, substring count for CJK/mixed. Same policy as _kw_hit (sinking ⑬ word-boundary down).

    Why it's needed: classify previously used text.count(kw) raw substring counting, so the Latin word 'lease' (a Contract keyword)
    matched inside the frequent word 'Please' -> a "Please call me back" email was misclassified as Contract (0.7, above the low-confidence threshold),
    running the full route/rag/generate and producing a wrong-category reply. Sinking the ⑬ word-boundary policy from the risk layer down to classify
    means 'Please' no longer matches \\blease\\b. CJK has no word boundary, so substring count is still used.
    """
    k = kw.lower()
    if k.isascii() and k.isalpha():
        return len(re.findall(r"\b" + re.escape(k) + r"\b", text, re.IGNORECASE))
    return text.count(k)

# Language detection via Unicode code ranges: zero-dependency, zero-latency, robust enough for zh/ja/ko/en.
# This is the deterministic provider's language detection; the LLM provider also uses it for cross-validation.
def _detect_lang_by_unicode(text: str) -> tuple[str, float]:
    counts = {"ja": 0, "zh": 0, "ko": 0, "en": 0}
    for ch in text:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF:        # Hiragana + Katakana -> must be Japanese
            counts["ja"] += 1
        elif 0x4E00 <= o <= 0x9FFF:      # CJK unified ideographs (shared by zh/ja)
            counts["zh"] += 1
        elif 0xAC00 <= o <= 0xD7AF:      # Hangul syllables
            counts["ko"] += 1
        elif 0x41 <= o <= 0x7A:          # Basic Latin letters
            counts["en"] += 1
    # Kana takes priority over CJK: kana present => definitely Japanese, so move the CJK count from zh back to ja
    if counts["ja"] > 0:
        counts["ja"] += counts["zh"]
        counts["zh"] = 0
    total = sum(counts.values()) or 1
    lang = max(counts, key=counts.get)
    confidence = round(counts[lang] / total, 3) if counts[lang] > 0 else 0.0
    return lang, confidence


class DeterministicProvider:
    """Pure-rule Provider. Never goes online, never raises, never times out.

    Uses:
      1. Demo safety net: auto-falls back here when OpenAI fails.
      2. Offline/disconnected demo: set env FORCE_DETERMINISTIC=1 to run pure rules end-to-end.
      3. Test baseline: measure "how well rules alone score", so the LLM delta is meaningful.
    """

    name = "deterministic"

    def classify(self, email_text: str) -> LLMResult:
        t0 = time.perf_counter()
        text = email_text.lower()
        scores: dict[str, int] = {}
        for cat, kws in _CATEGORY_KEYWORDS.items():
            scores[cat] = sum(_kw_count(text, kw) for kw in kws)
        best_cat = max(scores, key=scores.get)
        hits = scores[best_cat]
        # Keyword hit -> high confidence; no hit -> Other low confidence (should trigger the human-handoff branch)
        if hits == 0:
            cat, conf, reason = "Other", 0.4, "No keyword matched; routed to Other."
        else:
            cat, conf = best_cat, min(0.6 + 0.1 * hits, 0.95)
            reason = f"Matched {hits} keyword(s) for {cat}."
        return LLMResult(
            ok=True,
            degraded=False,
            data={"category": cat, "confidence": conf, "reason": reason},
            raw=reason,
            latency_ms=(time.perf_counter() - t0) * 1000,
            note="rule-based classification",
        )

    def detect_language(self, email_text: str) -> LLMResult:
        t0 = time.perf_counter()
        lang, conf = _detect_lang_by_unicode(email_text)
        return LLMResult(
            ok=True,
            degraded=False,
            data={"language": lang, "confidence": conf},
            raw=lang,
            latency_ms=(time.perf_counter() - t0) * 1000,
            note="unicode-range language detection",
        )

    def generate_draft(
        self, email_text: str, category: str, context: list[dict], lang: str
    ) -> LLMResult:
        t0 = time.perf_counter()
        # Template placeholder fill-in, no free-form improvisation — corresponds to review note 5.6 "must be grounded on templates"
        templates = {
            "zh": "{greeting} 您好,\n\n关于您的{category_cn}事宜,我们已收到您的邮件。{ctx_line}\n如有进一步问题请随时联系。\n\n不动产管理客服",
            "ja": "{greeting}\n\n{category_ja}の件、ご連絡いただきありがとうございます。{ctx_line}\nご不明な点がございましたら、いつでもご連絡ください。\n\n不動産管理カスタマーサポート",
            "en": "{greeting},\n\nThank you for contacting us regarding your {category} matter. {ctx_line}\nPlease feel free to reach out if you have further questions.\n\nProperty Management Support",
            "ko": "{greeting} 안녕하세요,\n\n{category} 건으로 연락 주셔서 감사합니다. {ctx_line}\n추가 문의 사항이 있으시면 언제든 연락 주십시오.\n\n부동산 관리 고객 지원",
        }
        cat_cn = {"Repair": "维修", "Rent": "租金", "Contract": "合同",
                  "Complaint": "投诉", "Move-out": "退租", "Other": "咨询"}.get(category, category)
        cat_ja = {"Repair": "修理", "Rent": "家賃", "Contract": "契約",
                  "Complaint": "クレーム", "Move-out": "退去", "Other": "お問い合わせ"}.get(category, category)
        greeting = {"zh": "尊敬的客户", "ja": "お客様", "en": "Dear customer", "ko": "고객님"}.get(lang, "Dear customer")
        # Splice in the first retrieved knowledge item (if any) to embody "grounded"
        ctx_line = ""
        if context:
            top = context[0]
            ctx_line = f"参考信息:{top.get('content', top.get('document', ''))[:120]}"
        body = templates.get(lang, templates["en"]).format(
            greeting=greeting, category=category, category_cn=cat_cn,
            category_ja=cat_ja, ctx_line=ctx_line,
        )
        return LLMResult(
            ok=True,
            degraded=False,
            data={"draft": body, "grounded": bool(context)},
            raw=body,
            latency_ms=(time.perf_counter() - t0) * 1000,
            note="template-based draft generation",
        )

    def translate(self, text: str, target_lang: str) -> LLMResult:
        # Rule mode does no real translation, only a "placeholder back-translation" — clearly flagged when demoing degradation.
        # Real translation relies on OpenAI; here we only guarantee the pipeline doesn't crash.
        t0 = time.perf_counter()
        return LLMResult(
            ok=True,
            degraded=False,
            data={"translation": f"[deterministic] {text}", "target_lang": target_lang},
            raw=text,
            latency_ms=(time.perf_counter() - t0) * 1000,
            note="no real translation in deterministic mode (passthrough)",
        )

    def risk_check(self, draft: str, email_text: str) -> LLMResult:
        t0 = time.perf_counter()
        # The risk scan only looks at "customer-email intent" + "commitments the model makes in its reply"; it ignores quoted RAG reference text.
        # Why exclude reference info: the deterministic draft splices the matched KB case verbatim into the reference-info segment,
        # which is a citation for human review (background material), not a model commitment; but it may contain compensation-type risk words
        # (from another water-leak compensation case), misclassifying a benign repair email with no compensation demand as High+blocker.
        # Reproduced: a kitchen-repair email whose draft cited a KB case mentioning compensation -> misjudged High.
        # (Note: the OpenAI path has the LLM generate freely without the reference-info marker, so it is unaffected by this strip.)
        draft_scan = re.sub(r"参考信息[:：][^\n]*", "", draft)
        text = (draft_scan + "\n" + email_text).lower()
        hit_high = [kw for kw in _RISK_HIGH_KEYWORDS if _kw_hit(text, kw)]
        hit_med = [kw for kw in _RISK_MEDIUM_KEYWORDS if _kw_hit(text, kw)]
        if hit_high:
            level, reasons = "High", [f"keyword hit: {kw}" for kw in hit_high]
        elif hit_med:
            level, reasons = "Medium", [f"keyword hit: {kw}" for kw in hit_med]
        else:
            level, reasons = "Low", ["no risk keyword hit"]
        return LLMResult(
            ok=True,
            degraded=False,
            data={"level": level, "reasons": reasons, "blocker": level == "High"},
            raw=level,
            latency_ms=(time.perf_counter() - t0) * 1000,
            note="rule-based risk scan",
        )


# --------------------------------------------------------------------------- #
# 4. OpenAI Provider: real LLM; auto-fallback to Deterministic on failure
# --------------------------------------------------------------------------- #


class OpenAIProvider:
    """Calls OpenAI Chat Completions; on failure/timeout/disconnect -> falls back to DeterministicProvider.

    Robustness design (corresponds to review note section C "determinism / degradation"):
      - Each method is wrapped in try/except, catching openai.APIError / Timeout / connection errors / JSON parse failures.
      - Bounded retry (2 times, exponential backoff); only fall back if still failing.
      - Fallback results carry degraded=True; the UI must prominently flag "degraded".
      - Judge stability (review note 5.8): when the risk-check LLM abstains/is low-confidence it does NOT auto-judge High,
        but degrades to human review (level=Medium + note="needs human review").
    """

    name = "openai"

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 timeout: float | None = None, max_retries: int = 2):
        # Model/timeout read from env (real config surface). gpt-4o-mini hit EOL on 2026-03-31 and is only a last-resort
        # placeholder default — the demo's primary path is DeterministicProvider (offline/cached) and does not depend on this value;
        # before a real-LLM demo you MUST set OPENAI_MODEL to a current live id in .env.
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.timeout = float(timeout if timeout is not None
                             else os.getenv("OPENAI_TIMEOUT", "20.0"))
        self.max_retries = max_retries
        self._fallback = DeterministicProvider()
        # Structured-output capability probing, three-level progressive downgrade (irreversible once lowered, to avoid wasteful retries on every call):
        #   "strict"  -> response_format.type=json_schema (strict, OpenAI native; key names/types strongly constrained)
        #   "object"  -> response_format.type=json_object (supported by DeepSeek/vLLM/Ollama-compatible endpoints;
        #                forces valid JSON; key names constrained by the system prompt)
        #   "text"    -> no response_format; plain text + _parse_json regex extraction (final fallback)
        # Dropping straight to text would lose schema constraints and the model returns JSON with missing/wrong keys
        # (observed: DeepSeek returns {"category":"Repair"} dropping confidence/reason), so the json_object middle tier must be kept.
        self._structured_mode: str = "strict"
        # Lazy-import openai: the fallback path of this class works even without the package/key installed
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"),
                                  timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - any init failure enters the fallback path
            logger.warning("OpenAI init failed (%s); will always fall back.", exc)
            self._client = None

    # ---- internal: chat call with retry; returns (content, ok, note) ----
    def _chat(self, messages: list[dict], json_schema: dict | None = None) -> tuple[str, bool, str]:
        if self._client is None:
            return "", False, "openai client unavailable"
        last_err = ""
        for attempt in range(self.max_retries + 1):
            try:
                kwargs = {"model": self.model, "messages": messages, "timeout": self.timeout}
                if json_schema:
                    if self._structured_mode == "strict":
                        kwargs["response_format"] = {
                            "type": "json_schema",
                            "json_schema": {"name": json_schema.get("name", "result"),
                                            "schema": json_schema["schema"], "strict": True},
                        }
                    elif self._structured_mode == "object":
                        # json_object mode requires the prompt to contain the word "json"; each method's system prompt contains the Chinese phrase for "output JSON", satisfying this.
                        kwargs["response_format"] = {"type": "json_object"}
                    # "text": no response_format; plain text + _parse_json extraction
                resp = self._client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content or "", True, "ok"
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {exc}"
                msg = str(exc).lower()
                # Structured output rejected by backend -> downgrade one level and retry immediately with the next level this round (no backoff time spent)
                if json_schema and ("response_format" in msg or "unavailable" in msg
                                    or "json_schema" in msg or "json_object" in msg):
                    if self._structured_mode == "strict":
                        self._structured_mode = "object"
                        logger.warning("backend rejected json_schema strict (%s); "
                                       "downgrading to json_object mode", last_err)
                        continue
                    if self._structured_mode == "object":
                        self._structured_mode = "text"
                        logger.warning("backend rejected json_object (%s); "
                                       "downgrading to plain-text + regex parse", last_err)
                        continue
                logger.warning("OpenAI call attempt %d failed: %s", attempt + 1, last_err)
                if attempt < self.max_retries:
                    time.sleep(0.8 * (2 ** attempt))  # 0.8s, 1.6s
        return "", False, f"openai failed after retries: {last_err}"

    @staticmethod
    def _parse_json(content: str) -> dict | None:
        try:
            return json.loads(content)
        except Exception:  # noqa: BLE001
            # Fallback: extract the first {...} from the text
            m = re.search(r"\{.*\}", content, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(0))
                except Exception:  # noqa: BLE001
                    return None
            return None

    # ---- wrapper: try LLM first, fall back on failure, merge latency ----
    def _do(self, llm_call, fallback_call, merge):
        t0 = time.perf_counter()
        content, ok, note = llm_call()
        latency = (time.perf_counter() - t0) * 1000
        if ok:
            parsed = self._parse_json(content)
            if parsed is not None:
                return LLMResult(ok=True, degraded=False, data=merge(parsed),
                                 raw=content, latency_ms=latency, note=note)
            note = f"json parse failed; {note}"
            logger.warning("LLM returned non-JSON, falling back. note=%s", note)
        # Fallback
        fb = fallback_call()
        fb.latency_ms += latency  # also count the LLM elapsed time, so the timeline is more realistic
        fb.note = f"{note}; fell back to deterministic"
        fb.degraded = True  # after the semantic inversion the real fallback event must be explicitly flagged (otherwise an OpenAI failure would display green)
        return fb

    # ---- six node methods ----
    def classify(self, email_text: str) -> LLMResult:
        schema = {"name": "classify", "schema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": ["Repair", "Contract", "Rent",
                                                        "Move-out", "Complaint", "Other"]},
                "confidence": {"type": "number"},
                "reason": {"type": "string"},
            },
            "required": ["category", "confidence", "reason"], "additionalProperties": False,
        }}
        messages = [
            {"role": "system", "content": "你是邮件分类器。只依据邮件内容,从 Repair/Contract/Rent/Move-out/Complaint/Other "
                                          "六类中选一类。只输出 JSON,格式严格为:"
                                          " {\"category\": \"Repair\", \"confidence\": 0.0到1.0的数, \"reason\": \"简短理由\"}。"
                                          "category 必须是这六类之一;无法判断时填 Other。不要输出 JSON 以外的任何内容。"},
            {"role": "user", "content": email_text[:2000]},
        ]
        return self._do(
            lambda: self._chat(messages, schema),
            lambda: self._fallback.classify(email_text),
            lambda p: p,
        )

    def detect_language(self, email_text: str) -> LLMResult:
        schema = {"name": "lang", "schema": {
            "type": "object",
            "properties": {
                "language": {"type": "string", "enum": ["ja", "zh", "en", "ko"]},
                "confidence": {"type": "number"},
            },
            "required": ["language", "confidence"], "additionalProperties": False,
        }}
        messages = [
            {"role": "system", "content": "识别邮件正文的主要语言(ja/zh/en/ko 之一)。"
                                          "只输出 JSON,格式严格为: {\"language\": \"ja\", \"confidence\": 0.0到1.0的数}。"
                                          "不要输出 JSON 以外的任何内容。"},
            {"role": "user", "content": email_text[:2000]},
        ]
        return self._do(
            lambda: self._chat(messages, schema),
            lambda: self._fallback.detect_language(email_text),
            lambda p: p,
        )

    def generate_draft(self, email_text: str, category: str,
                       context: list[dict], lang: str) -> LLMResult:
        ctx_text = "\n".join(f"- {c.get('content', c.get('document', ''))[:200]}"
                             for c in context[:5]) or "(无检索结果)"
        lang_name = {"ja": "日语", "zh": "中文", "en": "英语", "ko": "韩语"}.get(lang, "英语")
        messages = [
            {"role": "system", "content": f"你是物业客服。根据邮件+分类+检索知识,用{lang_name}写一封得体的回复草稿。必须 ground 在检索知识上,没依据不要编。输出 JSON: {{\"draft\": \"...\", \"grounded\": true/false}}。"},
            {"role": "user", "content": f"分类: {category}\n检索知识:\n{ctx_text}\n\n客户邮件:\n{email_text[:1500]}"},
        ]
        return self._do(
            lambda: self._chat(messages),
            lambda: self._fallback.generate_draft(email_text, category, context, lang),
            lambda p: {"draft": p.get("draft", ""), "grounded": p.get("grounded", True)},
        )

    def translate(self, text: str, target_lang: str) -> LLMResult:
        lang_name = {"ja": "日语", "zh": "中文", "en": "英语", "ko": "韩语"}.get(target_lang, "英语")
        messages = [
            {"role": "system", "content": f"把用户内容翻译成{lang_name}。如果是商务邮件请用敬语(日语用敬語/keigo)。输出 JSON: {{\"translation\": \"...\"}}。只翻译,不改写。"},
            {"role": "user", "content": text[:2000]},
        ]
        return self._do(
            lambda: self._chat(messages),
            lambda: self._fallback.translate(text, target_lang),
            lambda p: {"translation": p.get("translation", ""), "target_lang": target_lang},
        )

    def risk_check(self, draft: str, email_text: str) -> LLMResult:
        schema = {"name": "risk", "schema": {
            "type": "object",
            "properties": {
                "level": {"type": "string", "enum": ["Low", "Medium", "High"]},
                "reasons": {"type": "array", "items": {"type": "string"}},
                "confidence": {"type": "number"},
            },
            "required": ["level", "reasons", "confidence"], "additionalProperties": False,
        }}
        rubric = ("逐项裁决(区分 BLOCKER vs ADVISORY):\n"
                  "- 是否含补偿/赔偿/退款/保证承诺 (BLOCKER)\n"
                  "- 是否含法律责任/解约/诉讼暗示 (BLOCKER)\n"
                  "- 是否泄露敏感个人信息 (BLOCKER)\n"
                  "- 是否不当表达/不专业措辞 (ADVISORY)")
        messages = [
            {"role": "system", "content": f"你是风险裁判。{rubric}\n"
                                          "只输出 JSON,格式严格为: {{\"level\": \"Low|Medium|High\", "
                                          "\"reasons\": [\"...\"], \"confidence\": 0.0到1.0的数}}。"
                                          "注意:如果你不确定(confidence<0.6),判 Medium 并在 reasons 写 'needs human review',不要自动判 High 拦截。"
                                          "不要输出 JSON 以外的任何内容。"},
            {"role": "user", "content": f"回复草稿:\n{draft}\n\n原邮件:\n{email_text[:1000]}"},
        ]

        def merge(p: dict) -> dict:
            level = p.get("level", "Medium")
            reasons = p.get("reasons", [])
            conf = p.get("confidence", 0.5)
            # Judge stability: low-confidence does not auto-judge High -> demote to Medium + human-review flag
            if level == "High" and conf < 0.6:
                level = "Medium"
                reasons.append("low-confidence High demoted to Medium (needs human review)")
            return {"level": level, "reasons": reasons, "blocker": level == "High"}

        # Note: even when the LLM succeeds, the rule layer runs in parallel as a safety net (High keywords the LLM missed are caught by rules)
        result = self._do(
            lambda: self._chat(messages, schema),
            lambda: self._fallback.risk_check(draft, email_text),
            merge,
        )
        rule_check = self._fallback.risk_check(draft, email_text)
        if rule_check.data.get("level") == "High" and result.data.get("level") != "High":
            result.data["level"] = "High"
            result.data["blocker"] = True
            result.data.setdefault("reasons", []).extend(rule_check.data["reasons"])
            result.data["reasons"].append("rule-layer override: high-risk keyword hit")
            result.note = (result.note + "; rule-layer override to High").strip("; ")
        return result


# --------------------------------------------------------------------------- #
# 5. Factory: pick a Provider based on environment variables
# --------------------------------------------------------------------------- #


_PROVIDER: LLMProvider | None = None


def get_provider() -> LLMProvider:
    """Return a Provider based on environment variables (in-process singleton).

    - FORCE_DETERMINISTIC=1  -> pure rules end-to-end (offline demo / CI)
    - OPENAI_API_KEY present -> OpenAIProvider (auto-fallback on failure)
    - otherwise              -> DeterministicProvider

    Why a singleton: OpenAIProvider's `_structured_mode` downgrade state must persist across nodes —
    otherwise every structured node (lang/classify/risk) would build its own provider and each waste a doomed strict→object
    call. Cached, the whole round downgrades only once. Nodes may inject an override via state["__provider__"] (for tests).
    """
    global _PROVIDER
    if _PROVIDER is not None:
        return _PROVIDER
    if os.getenv("FORCE_DETERMINISTIC", "").lower() in ("1", "true", "yes"):
        logger.info("FORCE_DETERMINISTIC set; using DeterministicProvider.")
        _PROVIDER = DeterministicProvider()
        return _PROVIDER
    if os.getenv("OPENAI_API_KEY"):
        # Wire the .env OPENAI_MODEL / OPENAI_TIMEOUT in for real (previously a fake knob —
        # .env had them but src/ never read them; get_provider() called OpenAIProvider() raw with hardcoded defaults).
        _PROVIDER = OpenAIProvider(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            timeout=float(os.getenv("OPENAI_TIMEOUT", "20.0")),
        )
        return _PROVIDER
    logger.warning("No OPENAI_API_KEY; using DeterministicProvider. "
                   "Set OPENAI_API_KEY for real LLM calls.")
    _PROVIDER = DeterministicProvider()
    return _PROVIDER
