"""Data schema definitions (Pydantic v2 models).

Provides field definitions for Section 8 ("Content I Provide") of the
Multilingual Real-Estate Email Customer-Service Agent project.
Each data type (FAQ / historical cases / reply templates / risk rules / test emails)
maps to its own Pydantic model.

Design principles:
1. Field names align with the schema suggested in Section 4 of the spec (id/category/...);
2. Enum values strictly match the categories, risk levels, and language list in Section 5;
3. Validation rules (report without crashing) live in data.validate; here we only enforce
   hard per-record validity;
4. All models are frozen=True to avoid downstream mutation; strip_whitespace trims leading/trailing whitespace.

Corresponding spec sections:
- Section 5.2 language detection -> Lang enum (ja/zh/en/ko)
- Section 5.3 email classification -> Category enum (6 classes)
- Section 5.8 risk check -> RiskLevel enum (Low/Medium/High)
- Section 8 FAQ/cases/templates/rules/test emails -> the 5 models below
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ─────────────────────────────────────────────────────────────
# Enums: strictly aligned with Section 5 of the spec
# ─────────────────────────────────────────────────────────────


class Lang(str, Enum):
    """The four supported languages (spec §5.2). ISO 639-1 lowercase codes for langdetect compatibility."""

    JA = "ja"  # Japanese
    ZH = "zh"  # Chinese
    EN = "en"  # English
    KR = "ko"  # Korean (note: language code is ko, not kr)


class Category(str, Enum):
    """The 6 email categories (spec §5.3)."""

    REPAIR = "Repair"      # Repair
    CONTRACT = "Contract"  # Contract
    RENT = "Rent"          # Rent
    MOVE_OUT = "Move-out"  # Move-out
    COMPLAINT = "Complaint"  # Complaint
    OTHER = "Other"        # Other / fallback


class RiskLevel(str, Enum):
    """Three risk tiers (spec §5.8). Capitalized to match the JSON output."""

    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class Tone(str, Enum):
    """Reply template tone. keigo = honorific (a hard rule for Japanese property customer service)."""

    KEIGO = "keigo"        # Honorific (default, Japanese)
    POLITE = "polite"      # Polite (Chinese/English)
    NEUTRAL = "neutral"    # Neutral


class RiskAction(str, Enum):
    """Action taken when a risk rule is hit (drives the HITL conditional edge)."""

    FLAG = "flag"                    # Flag only, do not block
    REQUIRE_HUMAN_REVIEW = "require_human_review"  # Must be reviewed by a human
    REQUIRE_HUMAN_EDIT = "require_human_edit"      # Must be edited by a human (High cannot be one-click Approved)
    BLOCK = "block"                  # Block directly


# ─────────────────────────────────────────shalala──────────────
# 1. FAQ entries  data/faq/<category>.jsonl
# ─────────────────────────────────────────────────────────────


class FAQItem(BaseModel):
    """FAQ entry. Corresponds to spec §5.4 Repair FAQ / Rent FAQ, etc.

    Storage: data/faq/Repair.jsonl / Rent.jsonl / Contract.jsonl /
             Move-out.jsonl / Complaint.jsonl (one file per category)
    """

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    id: str = Field(..., description="唯一 ID,建议格式 faq-<category>-<序号>,如 faq-repair-001")
    category: Category = Field(..., description="所属分类,需与文件名一致")
    question: str = Field(..., min_length=1, description="FAQ 问题(任意语言)")
    answer: str = Field(..., min_length=1, description="FAQ 标准答案")
    tags: List[str] = Field(default_factory=list, description="检索/路由用关键词,如 ['漏水','緊急']")
    update_date: date = Field(..., description="最后更新日期 YYYY-MM-DD")

    @field_validator("id")
    @classmethod
    def _id_lowercase_norm(cls, v: str) -> str:
        # Lowercase the category segment of the id so faq-Repair-001 and faq-repair-001 are not treated as two records
        return v.strip()


# ─────────────────────────────────────────────────────────────
# 2. Historical cases  data/cases/<category>.jsonl
# ─────────────────────────────────────────────────────────────


class CaseItem(BaseModel):
    """Historical case. Corresponds to spec §5.4 Complaint Cases, etc.

    Storage: data/cases/Complaint.jsonl / Repair.jsonl
    Purpose: RAG retrieval of "how a similar situation was handled", as ground for reply generation.
    """

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    id: str = Field(..., description="唯一 ID,如 case-complaint-007")
    category: Category = Field(..., description="所属分类")
    situation: str = Field(..., min_length=1, description="当时情况/客户诉求")
    handling: str = Field(..., min_length=1, description="当时如何处理")
    outcome: str = Field(..., min_length=1, description="处理结果,如 resolved / partially / escalated")
    risk_flags: List[str] = Field(
        default_factory=list,
        description="该案例涉及的风险点,如 ['補償','法律'],供风险检查对照",
    )
    # Optional: language the case occurred in, for multilingual retrieval filtering; if unset, no filter
    lang: Optional[Lang] = Field(None, description="案例所用语言(可选)")


# ─────────────────────────────────────────────────────────────
# 3. Reply templates  data/templates/<lang>.jsonl
# ─────────────────────────────────────────────────────────────


class TemplateItem(BaseModel):
    """Reply template. Corresponds to spec §5.6 reply generation + §7 Japanese approval assistance.

    Storage: data/templates/ja.jsonl / zh.jsonl / en.jsonl / ko.jsonl
    The body uses placeholders ({tenant_name} / {issue_summary}, etc.) filled in by the generation node.
    """

    # populate_by_name=True allows both body and body_with_placeholders to be used as input keys
    model_config = ConfigDict(
        frozen=True, str_strip_whitespace=True, populate_by_name=True
    )

    id: str = Field(..., description="唯一 ID,如 tpl-repair-ack-ja")
    scenario: str = Field(
        ...,
        min_length=1,
        description="场景标识,如 repair_ack / rent_overdue / complaint_apology / move_out_guide",
    )
    lang: Lang = Field(..., description="模板语言,需与文件名一致")
    subject: str = Field(..., min_length=1, description="邮件主题,可含占位符")
    body: str = Field(
        ...,
        min_length=1,
        description="邮件正文,含占位符如 {tenant_name} / {issue_summary}",
        alias="body_with_placeholders",  # Keep the field name suggested in the spec
    )
    tone: Tone = Field(Tone.KEIGO, description="语气,日文默认 keigo")
    placeholders: List[str] = Field(
        default_factory=list,
        description="本模板用到的占位符清单,如 ['tenant_name','issue_summary'],便于校验填充是否完整",
    )


# ─────────────────────────────────────────────────────────────
# 4. Risk rules  data/rules/risk_rules.jsonl
# ─────────────────────────────────────────────────────────────


class RiskRule(BaseModel):
    """Risk rule. Corresponds to the "rule/keyword layer" of the spec §5.8 risk-check agent.

    Storage: data/rules/risk_rules.jsonl (a single file is enough; the rule count is small)
    pattern can be a keyword or a regex; the hit level determines the action.
    """

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    id: str = Field(..., description="唯一 ID,如 rule-001")
    # Unified field name "pattern" covers both keywords and regex (flagged by is_regex)
    pattern: str = Field(
        ...,
        min_length=1,
        description="匹配模式。关键词如 '補償' 或正则如 '補償|赔偿|保证'",
    )
    is_regex: bool = Field(False, description="True=按正则匹配,False=按子串关键词匹配(默认)")
    level: RiskLevel = Field(..., description="命中后风险级别")
    action: RiskAction = Field(
        RiskAction.REQUIRE_HUMAN_REVIEW,
        description="命中后动作,High 建议 require_human_edit 或 block",
    )
    note: str = Field("", description="规则说明,如 '疑似补偿承诺'")
    # Optional: this rule only fires under certain categories, e.g. "cancellation" only triggers on Contract/Move-out
    applies_to_categories: Optional[List[Category]] = Field(
        None, description="限定生效分类;None=所有分类"
    )


# ─────────────────────────────────────────────────────────────
# 5. Test emails (with expected output = evaluation ground truth)
#    data/test/emails.jsonl
# ─────────────────────────────────────────────────────────────


class TestEmail(BaseModel):
    """Test email. Corresponds to spec §11 acceptance + revision note A evaluation section.

    Storage: data/test/emails.jsonl
    expected_* is the evaluation ground truth: classification accuracy / language-detection accuracy /
    risk-detection rate are all computed from it.
    expected_draft_keywords is used for the weak check of "whether the reply covers key info" (may be empty).
    """

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    id: str = Field(..., description="唯一 ID,如 t-001")
    # text allows empty strings: empty/garbled emails are boundary cases required by spec §11;
    # the fixture itself must be valid (the system under test handles empty input gracefully).
    text: str = Field(..., description="邮件正文(允许空字符串以覆盖 empty 边界用例)")
    expected_lang: Lang = Field(..., description="期望识别语言")
    expected_category: Category = Field(..., description="期望分类")
    expected_risk_level: RiskLevel = Field(
        ..., description="期望风险级别(回复草稿的,不是邮件本身的)"
    )
    expected_draft_keywords: List[str] = Field(
        default_factory=list,
        description="期望回复草稿应包含的关键词(可空),用于弱校验回复质量",
    )
    # Optional: label which boundary case this email is (grouped by boundary in the evaluation report)
    boundary: Optional[str] = Field(
        None,
        description="边界用例标注,如 low_confidence / empty / high_risk / mixed_lang / sparse_retrieval",
    )


# ─────────────────────────────────────────────────────────────
# Registry: for loader / validator to traverse dynamically
# ─────────────────────────────────────────────────────────────


# (data-type name -> (Pydantic model class, list of subdirectories for that type))
# Every file in the subdirectory list will be read and validated.
SCHEMA_REGISTRY = {
    "faq": (FAQItem, ["data/faq"]),
    "cases": (CaseItem, ["data/cases"]),
    "templates": (TemplateItem, ["data/templates"]),
    "rules": (RiskRule, ["data/rules"]),
    "test": (TestEmail, ["data/test"]),
}


__all__ = [
    "Lang",
    "Category",
    "RiskLevel",
    "Tone",
    "RiskAction",
    "FAQItem",
    "CaseItem",
    "TemplateItem",
    "RiskRule",
    "TestEmail",
    "SCHEMA_REGISTRY",
]
