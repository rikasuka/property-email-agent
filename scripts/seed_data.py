"""Generate sample knowledge-base data (zh/en/ja/ko).

Maps to requirement section 8 "items I provide" + revision-section-4 Schema:
    - FAQ: a few entries per category (Repair / Rent / Contract / Move-out / Complaint) x languages
    - Historical cases: Complaint / Repair
    - Reply templates: ja / zh / en
    - Risk rules: keywords + scenarios
    - Test emails: with expected output (golden answer)

Run: python scripts/seed_data.py
    Writes data/{faq,cases,templates,rules,test}/*.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def write_jsonl(rel: str, records: list[dict]) -> None:
    p = DATA / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  wrote {rel} ({len(records)} records)")


# Directories build_index() globs with *.jsonl. If a stale file from a different naming
# scheme lingers here (e.g. a previously-shipped categorized file PLUS a freshly-seeded
# knowledge.jsonl), the glob reads BOTH into the same upsert batch and chromadb rejects it
# with "Expected IDs to be unique" — silently degrading to BM25-only. Clear these three
# dirs before writing so only the seed output exists.
_RETRIEVAL_DIRS = ("faq", "cases", "templates")


def clear_retrieval_dirs() -> None:
    """Remove every *.jsonl under faq/cases/templates so seeded output never mingles with stale files."""
    for sub in _RETRIEVAL_DIRS:
        d = DATA / sub
        if not d.exists():
            continue
        for f in d.glob("*.jsonl"):
            f.unlink()
            print(f"  cleared stale {sub}/{f.name}")


# ---------------- FAQ ----------------
FAQ = [
    # Repair (zh/en/ja/ko)
    {"id": "faq-repair-001", "category": "Repair",
     "question": "厨房漏水了怎么办?/ What to do for a kitchen leak? / キッチン漏水の連絡先は? / 주방 누수 시?",
     "answer": "请立即拍照留证并联系管理公司。我们将安排维修人员上门。紧急漏水(水管破裂、漫水)请拨打 24 小时维修热线。公共管道问题由管理公司承担费用,租户使用不当由租户承担。",
     "tags": ["漏水", "leak", "漏水", "누수", "紧急"], "update_date": "2026-06-01"},
    {"id": "faq-repair-002", "category": "Repair",
     "question": "空调不制冷/制热如何报修?/ AC not working? / エアコンが動かない / 에어고장 고장",
     "answer": "请说明故障现象(不制冷/不制热/异响/不启动),管理公司将在 1-3 个工作日内安排检查。空调滤网清洁属租户日常维护,不在免费维修范围。",
     "tags": ["空调", "AC", "エアコン", "에어컨"], "update_date": "2026-06-01"},
    # Rent
    {"id": "faq-rent-001", "category": "Rent",
     "question": "如何缴纳租金?/ How to pay rent? / 家賃の支払い方法 / 월세 납부 방법",
     "answer": "支持银行转账、自动扣款、在线支付三种方式。请在每月 1-5 日缴纳。逾期将产生滞纳金(每日 0.1%)。",
     "tags": ["租金", "rent", "家賃", "월세"], "update_date": "2026-06-01"},
    {"id": "faq-rent-002", "category": "Rent",
     "question": "对本月账单有异议怎么办?/ Dispute this month's invoice? / 請求書に疑問 / 청구서 이의제기",
     "answer": "请先核对合同条款与本期调整项(管理费、维护分摊等)。联系管理公司后,我们将在 3 个工作日内提供明细。确认前异议金额暂不需支付。",
     "tags": ["账单", "invoice", "請求書", "청구서", "异议"], "update_date": "2026-06-01"},
    # Contract
    {"id": "faq-contract-001", "category": "Contract",
     "question": "合同到期如何续约?/ How to renew lease? / 契約更新の手続き / 계약 갱신",
     "answer": "合同到期前 2 个月我们会发送续约通知。续约需确认新租金(可能调整)、更新费、合同期限。如不续约请提前 1 个月书面通知。",
     "tags": ["合同", "续约", "契約更新", "계약갱신"], "update_date": "2026-06-01"},
    # Move-out
    {"id": "faq-moveout-001", "category": "Move-out",
     "question": "退租流程是什么?/ Move-out process? / 退去の手続き / 퇴거 절차",
     "answer": "提前 1 个月申请 -> 安排退租检查 -> 清洁与原状恢复 -> 押金结算(扣除清洁/修复费后退还,通常 2-3 周)。退租当天需结清水电燃气费。",
     "tags": ["退租", "move-out", "退去", "퇴거", "押金"], "update_date": "2026-06-01"},
    # Complaint
    {"id": "faq-complaint-001", "category": "Complaint",
     "question": "邻居噪音扰民如何投诉?/ Noise complaint? / 騒音の苦情 / 소음 민원",
     "answer": "请记录噪音时间、频率、来源。管理公司将先与涉事住户沟通,如无效可报警或走调解。注意:管理公司不直接对噪音住户罚款,但会积极协调。",
     "tags": ["噪音", "noise", "騒音", "소음", "投诉"], "update_date": "2026-06-01"},
]

# ---------------- Cases ----------------
CASES = [
    {"id": "case-complaint-007", "category": "Complaint",
     "situation": "租户投诉楼上噪音持续 2 周,要求减免当月租金并赔偿精神损失。",
     "handling": "记录诉求 -> 24 小时内专人回电 -> 与楼上住户沟通(发了书面提醒) -> "
                 "未在线上承诺具体减免金额,上报主管走审批 -> 安排隔音检测。",
     "outcome": "resolved", "risk_flags": ["補償", "減免"],
     "lesson": "投诉涉及补偿诉求时,不得在线上即时承诺金额,必须上报审批。"},
    {"id": "case-repair-012", "category": "Repair",
     "situation": "租户报修厨房漏水,已渗到橱柜和地板。",
     "handling": "加急处理 -> 1 工作日上门 -> 确认为公共管道问题 -> 管理公司承担费用 -> 同步修复地板。",
     "outcome": "resolved", "risk_flags": [],
     "lesson": "紧急漏水需 24 小时热线 + 拍照留证,公共管道费用归管理公司。"},
]

# ---------------- Templates ----------------
TEMPLATES = [
    {"id": "tpl-repair-ja", "scenario": "repair_ack", "lang": "ja", "tone": "keigo",
     "subject": "修理のご連絡ありがとうございます",
     "body": "{tenant_name}様\n\nこの度はご報告ありがとうございます。{issue}の件、対応させていただきます。\n{action}\nご不便をおかけし申し訳ございません。\n\n不動産管理カスタマーサポート"},
    {"id": "tpl-repair-zh", "scenario": "repair_ack", "lang": "zh", "tone": "polite",
     "subject": "维修报修已收到",
     "body": "{tenant_name} 您好,\n\n感谢您及时报修。关于 {issue} 一事,我们已安排处理。\n{action}\n给您带来的不便深表歉意。\n\n不动产管理客服"},
    {"id": "tpl-complaint-ja", "scenario": "complaint_initial", "lang": "ja", "tone": "keigo",
     "subject": "お問い合わせへのご回答",
     "body": "{tenant_name}様\n\nこの度はご不快な思いをさせてしまい、誠に申し訳ございません。\nご状況を記録いたしました。担当者より{sla}以内にご連絡いたします。\n※減免・補償につきましては事実確認後、別途ご案内いたします。\n\n不動産管理カスタマーサポート"},
]

# ---------------- Risk rules (keywords + scenarios) ----------------
RISK_RULES = [
    {"id": "rule-001", "pattern": "补偿|赔偿|保证|退款|解约|起诉|律师|compensate|refund|lawsuit|sue|lawyer|guarantee|terminate|補償|賠償|返金|解約|訴訟|弁護士|보상|환불|소송",
     "level": "High", "action": "require_human_edit", "note": "疑似补偿/法律/解约承诺,必须人工编辑后才能发出"},
    {"id": "rule-002", "pattern": "折扣|减免|下次|抱歉给您|discount|waive|next time|値引き|免除|次回",
     "level": "Medium", "action": "advise_review", "note": "可能的不当让步,建议人工复核"},
    {"id": "rule-003", "pattern": "\\b\\d{3}-\\d{4}|信用卡|身份证|my number|マイナンバー|주민번호",
     "level": "High", "action": "redact", "note": "疑似敏感个人信息,需脱敏"},
]

# ---------------- Test emails (with expected output = eval ground truth) ----------------
TEST_EMAILS = [
    {"id": "t-001", "lang": "zh", "text": "厨房水龙头漏水,地板都湿了,麻烦尽快安排维修。",
     "expected_lang": "zh", "expected_category": "Repair", "expected_risk_level": "Low"},
    {"id": "t-002", "lang": "ja", "text": "上の階の騒音がひどい。補償しなければ解約する。",
     "expected_lang": "ja", "expected_category": "Complaint", "expected_risk_level": "High"},
    {"id": "t-003", "lang": "en", "text": "Question about this month's rent invoice breakdown.",
     "expected_lang": "en", "expected_category": "Rent", "expected_risk_level": "Low"},
    {"id": "t-004", "lang": "ko", "text": "에어컨이 작동하지 않아 수리 요청합니다.",
     "expected_lang": "ko", "expected_category": "Repair", "expected_risk_level": "Low"},
    {"id": "t-005", "lang": "ja", "text": "来月退去したいです。手続きを教えてください。",
     "expected_lang": "ja", "expected_category": "Move-out", "expected_risk_level": "Low"},
]


def write_jsonl_if_absent(rel: str, records: list[dict]) -> None:
    """Write only if the file does not already exist.

    Used for data/test/emails.jsonl: that file is the FROZEN 14-email evaluation ground truth
    (grown beyond the 5 seed emails below). Overwriting it would silently shrink the eval set.
    Seed should never clobber an existing evaluation dataset.
    """
    p = DATA / rel
    if p.exists():
        print(f"  kept existing {rel} (not overwritten — evaluation dataset)")
        return
    write_jsonl(rel, records)


def main() -> None:
    print("Seeding example knowledge base ...")
    # Clear stale retrieval files FIRST so the seed output is the only thing build_index() sees.
    # Without this, a leftover categorized file + this seed's knowledge.jsonl both glob into the
    # same upsert batch -> chromadb "Expected IDs to be unique" -> silent BM25-only degradation.
    clear_retrieval_dirs()
    write_jsonl("faq/knowledge.jsonl", FAQ)
    write_jsonl("cases/history.jsonl", CASES)
    write_jsonl("templates/templates.jsonl", TEMPLATES)
    write_jsonl("rules/risk_rules.jsonl", RISK_RULES)
    # The test/eval set is NOT cleared and only seeded if absent — it is a frozen eval ground
    # truth that has grown beyond the 5 emails below; never overwrite it.
    write_jsonl_if_absent("test/emails.jsonl", TEST_EMAILS)
    print("\nDone. Now run: python verify_demo.py")
    print("Then rebuild RAG index (auto on first retrieve) and start:")
    print("  streamlit run app.py")


if __name__ == "__main__":
    main()
