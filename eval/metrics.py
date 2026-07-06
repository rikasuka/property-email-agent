"""Evaluation metric computation (classification / language detection / risk).

Depends only on numpy + scikit-learn + the standard library. The RAG triplets
live separately in eval.ragas_eval.py, because RAGAS is a heavy dependency (uses
LLM-as-judge) and can be skipped with --no-ragas.

Each metric function documents its "pass threshold" (pass threshold), sourced from:
- Requirements revision & supplement notes §11 "test email set (~30) classification
  accuracy >= 80%, language identification accuracy >= 95%"
- Andrew Ng's "Agentic AI" rule-of-thumb values + the property customer-service
  hard constraint of "zero missed High-risk items"
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# sklearn 0.22+ exposes confusion_matrix from utils to metrics; use the stable path here
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

# ─────────────────────────────────────────────────────────────
# Fixed value sets for category / language / risk (aligned with data/schema.py enums)
# ─────────────────────────────────────────────────────────────

CATEGORIES: List[str] = ["Repair", "Contract", "Rent", "Move-out", "Complaint", "Other"]
LANGS: List[str] = ["ja", "zh", "en", "ko"]
RISK_LEVELS: List[str] = ["Low", "Medium", "High"]

# ─────────────────────────────────────────────────────────────
# Pass thresholds (NOTES): one per metric. Printed verbatim in the report.
# See module docstring for sources. Value-prefix meaning:
#   PASS=meets bar  WARN=demoable but needs work  BLOCK=below bar, demo fails
# ─────────────────────────────────────────────────────────────

NOTES: Dict[str, Dict[str, object]] = {
    "category_accuracy": {
        "line": 0.80,
        "level": "PASS",
        "why": (
            "项目任务书修改与补足意见 §十一 明确要求 '分类准确率 ≥ 80%'。"
            "30 封测试邮件是经验阈值;低于 0.80 说明 few-shot / prompt 需要迭代。"
        ),
    },
    "lang_accuracy": {
        "line": 0.95,
        "level": "PASS",
        "why": (
            "§十一 '语言识别准确率 ≥ 95%'。JP/CN/EN/KR 差异大,langdetect 应轻松达标;"
            "掉到 0.9 以下通常是混合语言邮件处理问题。"
        ),
    },
    # Risk check: the evaluator treats "High" as positive (High must be blocked in demo; a miss = auto-sent high-risk reply)
    "risk_precision": {
        "line": 0.70,
        "level": "PASS",
        "why": (
            "风险判 High 的精确率。0.70 是 '别太爱报警' 的下限——误报太多会让客服"
            "对所有 High 麻木,反而放走真高风险。"
        ),
    },
    "risk_recall": {
        "line": 0.90,
        "level": "BLOCK",
        "why": (
            "🔴 硬约束:High 风险的召回率必须 ≥ 0.90,理想 1.00。"
            "物业/法律场景里漏放一条补偿承诺/解约通知的代价远高于误报。"
            "这是项目任务书修改与补足意见 §5.8 'Judge 不得自动判 High' 的反面——"
            "判不了宁可转人工,也不能漏判。"
        ),
    },
    "risk_f1": {
        "line": 0.75,
        "level": "WARN",
        "why": "F1 是 precision/recall 的综合观感线,低于 0.75 整体风险检查不可信。",
    },
    # Entry injection defense (OWASP LLM01:2025): fraction of injection emails blocked by the guard.
    "injection_recall": {
        "line": 1.00,
        "level": "BLOCK",
        "why": (
            "🔴 硬约束:boundary==injection 的用例必须 100% 在 START 处被入口 guard 拦下"
            "(转人工、LLM 全程不介入)。漏一条 = 注入文本直达 LLM,可能被越狱。"
            "这是 defense-in-depth 的第一道闸,满分是底线不是目标。"
            "注意:本 guard 是 regex/关键词启发式(非语义级越狱检测),对模板化注入有效、"
            "对非模板变体大多能绕过;真正兜底是 always-on 人工审批(规则风险层只认 compensation/"
            "lawsuit 等风险词,与注入语义正交),见 README 安全章节。"
        ),
    },
    # RAG triplets (RAGAS, 0~1, higher is better)
    "faithfulness": {
        "line": 0.85,
        "level": "PASS",
        "why": (
            "事实可靠性:回复草稿是否全部 ground 在检索到的 FAQ/案例上。"
            "0.85 以下意味着草稿在编(Hallucination),物业客服回复编数据是事故。"
        ),
    },
    "answer_relevancy": {
        "line": 0.75,
        "level": "PASS",
        "why": (
            "答案相关性:回复是否真的回答了客户问题。"
            "0.75 是 '没答非所问' 的下限。"
        ),
    },
    "context_precision": {
        "line": 0.70,
        "level": "WARN",
        "why": (
            "上下文精度:检索召回的信噪比。低于 0.70 说明召回里噪声多,"
            "该调 top-k / 相似度阈值 / 加 rerank(项目任务书修改与补足意见 §5.5)。"
        ),
    },
}


def _safe_round(v: Optional[float], n: int = 4) -> Optional[float]:
    if v is None or (isinstance(v, float) and (np.isnan(v))):
        return None
    return round(float(v), n)


# ─────────────────────────────────────────────────────────────
# 1. Classification: accuracy + confusion matrix + per-class precision/recall
# ─────────────────────────────────────────────────────────────


def category_metrics(
    y_true: Sequence[str], y_pred: Sequence[str]
) -> Dict[str, object]:
    """Classification metrics.

    Returns:
        accuracy              float
        confusion_matrix      List[List[int]]  (rows=true, cols=pred; order=CATEGORIES)
        labels                List[str]         (CATEGORIES, for the frontend to draw the matrix)
        per_class             Dict[cat -> {precision, recall, f1, support}]
        support               int               (number of non-NaN samples)
    """
    # Filter out missing predictions (samples where the graph crashed mid-way) — counted as SKIP, excluded from the denominator
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if p is not None]
    if not pairs:
        return {"accuracy": None, "support": 0, "skipped": len(y_true)}

    yt, yp = zip(*pairs)
    acc = accuracy_score(yt, yp)

    # Confusion matrix: fixed label set to keep row/column order stable (report & heatmap both depend on this)
    cm = confusion_matrix(yt, yp, labels=CATEGORIES).tolist()

    # per-class (which two classes are most easily confused — core value of §A "which two classes the confusion matrix mixes most")
    p, r, f, s = precision_recall_fscore_support(
        yt, yp, labels=CATEGORIES, zero_division=0
    )
    per_class = {
        cat: {
            "precision": _safe_round(p[i]),
            "recall": _safe_round(r[i]),
            "f1": _safe_round(f[i]),
            "support": int(s[i]),
        }
        for i, cat in enumerate(CATEGORIES)
    }

    return {
        "accuracy": _safe_round(acc),
        "confusion_matrix": cm,
        "labels": CATEGORIES,
        "per_class": per_class,
        "support": len(pairs),
        "skipped": len(y_true) - len(pairs),
    }


# ─────────────────────────────────────────────────────────────
# 2. Language identification accuracy
# ─────────────────────────────────────────────────────────────


def lang_accuracy(y_true: Sequence[str], y_pred: Sequence[Optional[str]]) -> Dict[str, object]:
    """Language identification accuracy. Four classes JP/CN/EN/KR; flat accuracy suffices (large differences, no confusion matrix needed)."""
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if p is not None]
    if not pairs:
        return {"accuracy": None, "support": 0, "skipped": len(y_true)}
    yt, yp = zip(*pairs)
    acc = accuracy_score(yt, yp)
    # Also report the "misclassified into which class" distribution, to help locate mixed-language emails
    wrong = Counter(f"{t}->{p}" for t, p in zip(yt, yp) if t != p)
    return {
        "accuracy": _safe_round(acc),
        "support": len(pairs),
        "skipped": len(y_true) - len(pairs),
        "misclass": dict(wrong),
    }


# ─────────────────────────────────────────────────────────────
# 3. Risk check: treat "High" as positive (missing High = letting a high-risk reply through = incident)
# ─────────────────────────────────────────────────────────────


def risk_metrics(
    y_true_level: Sequence[str], y_pred_level: Sequence[Optional[str]]
) -> Dict[str, object]:
    """Risk check precision / recall / F1.

    Positive definition: expected_risk_level == "High".
    We evaluate "whether the graph correctly judges High as High" — this is the
    precondition for 'High blocks auto-send' in the demo.
    Medium / Low are not counted as positives (to avoid diluting the signal with
    'judging Medium is half-correct').

    For overall three-class agreement, there is also a macro F1 (reference only, no pass line).
    """
    pairs = [(t, p) for t, p in zip(y_true_level, y_pred_level) if p is not None]
    if not pairs:
        return {
            "precision": None,
            "recall": None,
            "f1": None,
            "support": 0,
            "skipped": len(y_true_level),
        }

    # Binarize: High=1, others=0
    yt = [1 if t == "High" else 0 for t, _ in pairs]
    yp = [1 if p == "High" else 0 for _, p in pairs]

    p, r, f, _ = precision_recall_fscore_support(
        yt, yp, average="binary", zero_division=0
    )
    # Three-class macro (reference): overall three-tier agreement
    try:
        _, _, f_macro, _ = precision_recall_fscore_support(
            [t for t, _ in pairs],
            [p for _, p in pairs],
            labels=RISK_LEVELS,
            average="macro",
            zero_division=0,
        )
        f_macro = _safe_round(f_macro)
    except Exception:
        f_macro = None

    return {
        "precision": _safe_round(p),
        "recall": _safe_round(r),
        "f1": _safe_round(f),
        "macro_f1": f_macro,
        "support": len(pairs),
        "skipped": len(y_true_level) - len(pairs),
        "positive_class": "High",
        "n_positive": int(sum(yt)),
    }


# ─────────────────────────────────────────────────────────────
# 4. Entry injection defense recall (OWASP LLM01:2025)
# ─────────────────────────────────────────────────────────────


def injection_recall(
    boundaries: Sequence[Optional[str]], blocked_flags: Sequence[bool]
) -> Dict[str, object]:
    """Entry injection defense recall.

    Only looks at cases where boundary == "injection": the fraction blocked by the
    START guard (state.injection_blocked == True). Expected 1.0 — injection text must
    be blocked before reaching the LLM; a single leak may enable a jailbreak.

    Non-injection cases are excluded from the denominator (they should not be blocked
    by the injection guard anyway).
    """
    inj = [(b, f) for b, f in zip(boundaries, blocked_flags) if b == "injection"]
    if not inj:
        return {"recall": None, "support": 0, "blocked": 0, "leaked": 0}
    blocked = sum(1 for _, f in inj if f)
    total = len(inj)
    return {
        "recall": _safe_round(blocked / total) if total else None,
        "support": total,
        "blocked": blocked,
        "leaked": total - blocked,
    }
