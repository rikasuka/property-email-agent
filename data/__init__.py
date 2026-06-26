"""data package: data Schema + loader + validation script.

- data.schema   : Pydantic model definitions (5 data types + enums)
- data.loader   : Read and validate from .jsonl (report without crashing)
- data.validate : CLI validation entry point: python -m data.validate

Corresponds to requirements spec section 8 (content I am responsible for providing) + revision notes chapter 4 (data Schema).
"""

from .schema import (
    SCHEMA_REGISTRY,
    CaseItem,
    Category,
    FAQItem,
    Lang,
    RiskAction,
    RiskLevel,
    RiskRule,
    TemplateItem,
    TestEmail,
    Tone,
)
from .loader import (
    load_all,
    load_cases,
    load_faq,
    load_rules,
    load_templates,
    load_test_emails,
    load_type,
)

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
    "load_all",
    "load_type",
    "load_faq",
    "load_cases",
    "load_templates",
    "load_rules",
    "load_test_emails",
]
