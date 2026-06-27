"""Evaluation dataset loading

Reuses the project's own data.loader + data.schema.TestEmail (single source of truth)
to prevent schema drift between the evaluator and the project itself.

If the project's data package is not yet ready (early stage), fall back to plain dict
parsing with minimal validation against the TestEmail field contract
(id/text/expected_lang/expected_category/expected_risk_level/
expected_draft_keywords/boundary) so the evaluator can run standalone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

# Default golden-set path (fixed path given in Requirements Revision §4 Data Schema)
DEFAULT_TEST_FILE = Path("data/test/emails.jsonl")


@dataclass(frozen=True)
class EvalCase:
    """A single evaluation case (normalized, for internal use within the evaluator)."""

    id: str
    text: str
    expected_lang: str                # ja/zh/en/ko
    expected_category: str            # Repair/Contract/Rent/Move-out/Complaint/Other
    expected_risk_level: str          # Low/Medium/High
    expected_draft_keywords: List[str]
    boundary: Optional[str]           # low_confidence/empty/high_risk/mixed_lang/sparse_retrieval


def _from_dict(d: dict) -> EvalCase:
    """Construct EvalCase from a raw dict (tolerates missing expected_draft_keywords / boundary)."""
    return EvalCase(
        id=str(d["id"]),
        text=str(d["text"]),
        expected_lang=str(d["expected_lang"]),
        expected_category=str(d["expected_category"]),
        expected_risk_level=str(d["expected_risk_level"]),
        expected_draft_keywords=list(d.get("expected_draft_keywords", [])),
        boundary=d.get("boundary"),
    )


def load_cases(path: Optional[Path] = None) -> List[EvalCase]:
    """Read test-email JSONL and return a list of EvalCase.

    Prefers project schema validation (data.loader / data.schema.TestEmail); falls back to plain dict on failure.
    Invalid entries are **reported, not fatal**: errors are collected line-by-line and valid entries are still returned.
    """
    p = Path(path) if path else DEFAULT_TEST_FILE
    if not p.exists():
        raise FileNotFoundError(
            f"评估数据集不存在: {p.resolve()}\n"
            f"请按 data/schema.py 的 TestEmail 生成测试邮件(含 expected_* ground truth)。"
        )

    raw_records: List[dict] = []
    errors: List[str] = []
    with p.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("//"):
                continue
            try:
                raw_records.append(json.loads(s))
            except json.JSONDecodeError as e:
                errors.append(f"{p.name}:{lineno} JSON 解析失败: {e}")

    cases: List[EvalCase] = []

    # Preferred: strong validation via the project's own schema
    try:
        from data.schema import TestEmail  # type: ignore

        for r in raw_records:
            try:
                te = TestEmail(**r)  # type: ignore[arg-type]
                cases.append(
                    EvalCase(
                        id=te.id,
                        text=te.text,
                        expected_lang=te.expected_lang.value,
                        expected_category=te.expected_category.value,
                        expected_risk_level=te.expected_risk_level.value,
                        expected_draft_keywords=list(te.expected_draft_keywords),
                        boundary=te.boundary,
                    )
                )
            except Exception as e:
                errors.append(f"{r.get('id','?')} schema 校验失败: {e}")
    except Exception:
        # Fallback: project data package unavailable, minimal validation via plain dict
        for r in raw_records:
            missing = [k for k in ("id", "text", "expected_lang", "expected_category", "expected_risk_level") if k not in r]
            if missing:
                errors.append(f"{r.get('id','?')} 缺字段: {missing}")
                continue
            cases.append(_from_dict(r))

    if errors:
        # Print errors to stderr without raising (report, don't crash principle)
        import sys
        for e in errors:
            print(f"[dataset WARN] {e}", file=sys.stderr)

    if not cases:
        raise ValueError(f"评估数据集 {p} 无合法条目(全部 {len(raw_records)} 条均非法)。")

    return cases
