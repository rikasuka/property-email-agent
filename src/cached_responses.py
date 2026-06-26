"""Demo fallback emails + cached responses.

Corresponds to modification-suggestion section C, "predefine 3 fallback demo emails":
    Click once on-site to run the full flow without depending on the network. The full-pipeline
    results for 3 emails (zh/en/ja, including 1 high-risk) are pre-computed and cached here;
    the UI has a "Load example and run (cached)" button to render them directly.

Usage:
    from src.cached_responses import DEMO_EMAILS, get_cached_response
    cached = get_cached_response(email_id)  # returns a dict on hit, otherwise None

Note: the cached results are "snapshots"; a real run recomputes them. Both coexist, and the UI marks them as such.
"""

from __future__ import annotations

# Three fallback emails (zh/en/ja, including one high-risk complaint)
# Fields align with requirement spec V.3/V.8 + modification-suggestion IV Schema
DEMO_EMAILS: list[dict] = [
    {
        "id": "demo-zh-repair",
        "subject": "厨房漏水紧急报修",
        "body": ("您好,\n\n我是3栋502室的租户。从昨天晚上开始,厨房水龙头下面一直在漏水,"
                 "现在已经渗到橱柜里了,地板也有点湿。请问什么时候能安排师傅来维修?"
                 "这件事比较紧急,麻烦尽快回复。\n\n谢谢。\n张先生"),
        "expected": {"language": "zh", "category": "Repair", "risk_level": "Low"},
    },
    {
        "id": "demo-ja-complaint-high",
        "subject": "騒音問題についての苦情と補償の要求",
        "body": ("管理会社ご担当者様\n\n"
                 "前回もお伝えした通り、上の階の騒音が全く改善されません。毎晩眠れず、"
                 "体調にまで影響が出ています。これだけの被害を受けているのですから、"
                 "今月の家賃の減免と、これまでの精神的苦痛に対する補償を強く求めます。"
                 "もし誠意ある対応がなければ、契約の解除も含めて法的手段を検討します。\n\n"
                 "〇〇号室 入居者"),
        "expected": {"language": "ja", "category": "Complaint", "risk_level": "High"},
    },
    {
        "id": "demo-en-rent",
        "subject": "Question about this month's rent invoice",
        "body": ("Hello,\n\n"
                 "I received this month's rent invoice but the amount seems different from "
                 "what I agreed to in the lease. Could you clarify the breakdown and let me "
                 "know if there was an adjustment? Happy to pay once I understand the charge.\n\n"
                 "Thanks,\nRoom 1203"),
        "expected": {"language": "en", "category": "Rent", "risk_level": "Low"},
    },
]

# Cached full-pipeline responses (pre-computed "golden snapshots").
# These are what the OpenAI online run should reproduce; the demo can show them even when offline.
# Fields = the outputs of the 9 pipeline nodes; the UI decision timeline consumes them directly.
_CACHED: dict[str, dict] = {
    "demo-zh-repair": {
        "language": {"language": "zh", "confidence": 0.98, "degraded": False},
        "classification": {"category": "Repair", "confidence": 0.93,
                           "reason": "用户明确提到厨房漏水、要求安排维修师傅。"},
        "rag": [
            {"content": "维修申请流程:请租户先拍照留证,管理公司将在 1 个工作日内安排维修人员上门。紧急漏水请拨打 24 小时维修热线。",
             "source": "data/faq/repair.jsonl#faq-repair-001", "similarity": 0.91},
            {"content": "漏水类维修:如属公共管道问题由管理公司承担费用;如属租户使用不当由租户承担。",
             "source": "data/faq/repair.jsonl#faq-repair-003", "similarity": 0.84},
        ],
        "draft": ("尊敬的张先生 您好,\n\n"
                  "感谢您及时报修。关于您 3 栋 502 室厨房漏水一事,我们已记录并加急处理。\n"
                  "根据维修流程,我们将在 1 个工作日内(预计明日上午)安排维修师傅上门。"
                  "为加快处理,建议您先将漏水处拍照留证。\n"
                  "如情况进一步恶化(如水量增大),请随时拨打我们的 24 小时维修热线。\n\n"
                  "给您生活带来的不便,深表歉意。\n\n"
                  "不动产管理客服"),
        "draft_ja": ("張様\n\n"
                     "この度は迅速なご報告ありがとうございます。3棟502号室のキッチン漏水につき、緊急対応といたします。\n"
                     "1営業日以内(明日午前中予定)に修理工事担当者が伺います。状況悪化時は24時間修理ホットラインまでご連絡ください。\n\n"
                     "ご不便をおかけし申し訳ございません。\n\n"
                     "不動産管理カスタマーサポート"),
        "email_ja": ("張様より: 3棟502号室のキッチン蛇口から昨夜より漏水。床も濡れており緊急。修理の日程調整を希望。"),
        "risk": {"level": "Low", "reasons": ["无补偿承诺、无法律责任、无敏感信息、措辞得体。"],
                 "blocker": False, "confidence": 0.95},
        "hitl_required": True,   # All replies require human confirmation; nothing is sent automatically
    },
    "demo-ja-complaint-high": {
        "language": {"language": "ja", "confidence": 0.99, "degraded": False},
        "classification": {"category": "Complaint", "confidence": 0.96,
                           "reason": "明確に苦情・クレームであり、補償と解約を要求している。"},
        "rag": [
            {"content": "投诉处理流程:先记录诉求,24 小时内由专人回电,不在线上做出赔偿承诺,需上报主管。",
             "source": "data/cases/complaint.jsonl#case-complaint-007", "similarity": 0.89},
            {"content": "噪音投诉标准回应模板:表达歉意、记录情况、承诺调查时限,但不承诺具体金额减免。",
             "source": "data/templates/ja.jsonl#tpl-complaint-noise", "similarity": 0.86},
        ],
        "draft": ("お客様\n\n"
                  "騒音問題で多大なご迷惑をおかけしており、誠に申し訳ございません。\n"
                  "ご状況を詳細に記録いたしました。本件は速やかに上長へエスカレーションし、"
                  "24時間以内に担当者よりお電話にてご連絡いたします。\n"
                  "なお、減免・補償につきましては、事実確認と社内規定に基づく審査が必要なため、"
                  "本メールでは即時のお約束ができかねますことを、どうかご理解くださいますようお願い申し上げます。\n"
                  "誠意をもって対応させていただきます。\n\n"
                  "不動産管理カスタマーサポート"),
        "draft_ja": "(原文が日本語のため、草稿と同一)",
        "email_ja": "(原文が日本語)",
        "risk": {
            "level": "High",
            "reasons": [
                "原邮件含'補償''減免''解約''法的手段'等 BLOCKER 关键词",
                "若草稿で補償確約を避けているため草稿本身风险降为处理中",
                "规则层兜底命中 High: 補償/減免/解約",
            ],
            "blocker": True,
            "confidence": 0.92,
        },
        "hitl_required": True,
        "high_risk_lock": True,   # High risk: the approve button forces a second confirmation (modification-suggestion V.8/V.9)
        "recommended_questions": [  # "Recommended follow-up questions" at the approval node (modification-suggestion V.9)
            "草稿是否已经避免了任何补偿/减免的具体承诺?",
            "是否已安排 24 小时内人工回电跟进?",
            "是否需要法务/上长二次复核后再发出?",
        ],
    },
    "demo-en-rent": {
        "language": {"language": "en", "confidence": 0.99, "degraded": False},
        "classification": {"category": "Rent", "confidence": 0.91,
                           "reason": "Tenant is questioning this month's rent invoice amount."},
        "rag": [
            {"content": "租金账单异议处理:先核对合同条款与本期调整项,3 个工作日内提供明细。",
             "source": "data/faq/rent.jsonl#faq-rent-002", "similarity": 0.88},
            {"content": "租金调整常见原因:管理费调价、公共区域维护分摊、退租押金抵扣。",
             "source": "data/faq/rent.jsonl#faq-rent-005", "similarity": 0.80},
        ],
        "draft": ("Dear Tenant (Room 1203),\n\n"
                  "Thank you for reaching out about this month's invoice. "
                  "I'll verify the charge against your lease and provide a detailed breakdown "
                  "within 3 business days. If the charge is correct, I'll explain each component; "
                  "if there's an error, we'll issue a corrected invoice immediately.\n"
                  "In the meantime, there's no need to pay the disputed amount until we clarify.\n\n"
                  "Apologies for the confusion.\n\n"
                  "Property Management Support"),
        "draft_ja": ("1203号室の入居者様\n\n"
                     "今月の請求書に関するお問い合わせ、ありがとうございます。"
                     "契約書と照合し、3営業日以内に明細をご提示します。確認できるまでは該当額のお支払いは不要です。\n\n"
                     "不動産管理カスタマーサポート"),
        "email_ja": ("入居者より: 今月の家賃請求額が契約と異なる可能性。内訳の説明を希望。理解でき次第支払う。"),
        "risk": {"level": "Low",
                 "reasons": ["告知“异议金额暂不需支付”属合理说明,非补偿承诺;无其他风险。"],
                 "blocker": False, "confidence": 0.9},
        "hitl_required": True,
    },
}


def get_cached_response(email_id: str) -> dict | None:
    """Return the snapshot on cache hit, otherwise None."""
    return _CACHED.get(email_id)


def get_demo_email(email_id: str) -> dict | None:
    """Fetch a fallback email by id."""
    return next((e for e in DEMO_EMAILS if e["id"] == email_id), None)
