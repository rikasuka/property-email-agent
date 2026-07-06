"""UI internationalization bundle for the Streamlit front-end (JA / ZH / EN, default JA).

Maps to feedback #106 ("UI 三语切换,默认日文"). This module is PURE DATA + a lookup helper — it
does not import Streamlit, so it is unit-testable and has no hidden session_state coupling. app.py
reads the active language from `st.session_state["lang"]` and passes it to `tr()`.

Design decisions (corresponds to the research结论: homegrown dict bundle):
    - `tr(lang, key, **fmt)` returns STRINGS[lang][key] if present, else the English fallback, else
      the raw key. The "else raw key" branch is what lets it handle the REAL-run timeline notes,
      which are free text emitted by the frozen v1 nodes (language_detection / classification / ...),
      NOT keys — those pass through unchanged. The CACHED timeline notes use dotted keys
      ("note.cached.*") so they DO localize dynamically even after a language switch.
    - Technical terms stay English across all languages (Agent / RAG / LangGraph / HITL / Self-RAG /
      BM25 / RRF / Blocker / Approve / Edit / Reject), matching the audience (engineers reviewing the
      portfolio) and avoiding inconsistent translations of load-bearing terms. Only chrome prose
      (headers, hints, status messages) is translated.
    - Domain values with an English source-of-truth (risk level High/Medium/Low, category
      Repair/Complaint/.../Other, decision approve/edit/reject) get an OPTIONAL localized display
      via tr_level / tr_cat / tr_decision, each falling back to the raw value if no translation is
      defined — so an unexpected value never renders as a broken key.
    - LANGS is the ordered (code, native-name) list the language selector renders. Adding KO is a
      one-line append + a "ko" block; out of scope for the feedback's "三语" (three-language) ask.
"""
from __future__ import annotations

# Language selector options: (code, native display name). Order = display order; default is LANGS[0].
LANGS: list[tuple[str, str]] = [
    ("ja", "日本語"),
    ("zh", "中文"),
    ("en", "English"),
]

DEFAULT_LANG = "ja"


# --------------------------------------------------------------------------- #
# Message catalog. Keys are stable identifiers; values are per-language prose.
# A missing key falls back to English, then to the raw key (see tr()).
# --------------------------------------------------------------------------- #

STRINGS: dict[str, dict[str, str]] = {
    # ============================ Japanese ============================
    "ja": {
        # ---- page chrome ----
        "page_title": "多言語 不動産メール カスタマーサポート Agent",
        "title": "🏢 多言語 不動産メール カスタマーサポート Agent",
        "page.title": "多言語 不動産メール カスタマーサポート Agent",
        "caption": "LangGraph ワークフロー · RAG · HITL · 多言語 · 確定論的フォールバック · 不動産管理",

        # ---- sidebar ----
        "sidebar.env_status": "環境ステータス",
        "sidebar.kb_docs": "ナレッジベース文書数",
        "sidebar.llm_mode": "LLM モード",
        "sidebar.mode.openai": "OpenAI(実 LLM)",
        "sidebar.mode.deterministic": "ルールモード(オフライン)",
        "sidebar.deterministic_warn": "現在ルールモードです。OPENAI_API_KEY を設定すると実 LLM を有効化できます。",
        "sidebar.http_mode": "🔀 フロント/バック分離:本 UI は HTTP 経由で FastAPI バックエンドを呼び出します(API_BASE_URL 設定済み)。",
        "sidebar.direct_mode": "単体モード:LangGraph をプロセス内で実行(API_BASE_URL 未設定)。",
        "sidebar.demo_tips_title": "デモの手順",
        "sidebar.demo_tips.1": "1. サンプルメール(中/英/日)を選ぶか、自由に貼り付け",
        "sidebar.demo_tips.2": "2. **キャッシュ実行** または **実 LLM 実行** をクリック",
        "sidebar.demo_tips.3": "3. 承認ノードで Approve / Edit / Reject",
        "sidebar.demo_tips.4": "4. 下の意思決定タイムライン + ログを確認",
        "sidebar.lang_label": "表示言語 / Language",

        # ---- input area ----
        "input.heading": "1. メール入力",
        "input.sample_label": "サンプルメールを読み込み(フォールバック)",
        "input.uploader_label": "📎 またはローカルのメール文書をアップロード(.txt / .md / .eml)",
        "input.uploader_help": ".txt/.md プレーンテキスト、および .eml(RFC822 メール、件名と本文を自動解析)に対応。アップロード後、本文が下の欄に読み込まれ、編集してから実行できます。",
        "input.upload_parse_fail": "ファイルを解析できません:.txt/.md(プレーンテキスト)または .eml(メールエクスポート)を使用するか、欄に直接貼り付けてください。",
        "input.upload_success": "✅ 「{name}」({n} 文字)を読み込みました。下の欄で編集後、実行を押してください。",
        "input.body_label": "メール本文(編集可)",
        "input.eml_subject": "件名/Subject: {subject}",

        # ---- run mode column ----
        "runmode.title": "**実行モード**",
        "runmode.cached_btn": "🟢 実行(キャッシュ保底)",
        "runmode.cached_help": "内蔵スナップショット使用、ネットワーク不要、現場で必ず表示",
        "runmode.real_btn": "🔵 実行(実 LLM)",
        "runmode.real_help": "OpenAI を呼び出し全フローを実行、失敗時は自動フォールバック",
        "runmode.expected": "**期待値**:言語 `{email_lang}` / 分類 `{email_cat}` / リスク `{email_risk}`",

        # ---- run section ----
        "run.no_cache": "このメールにはキャッシュがありません。実 LLM 実行を使用してください。",
        "run.spinner": "Agent 実行中 ...",
        "run.exception": "実行エラー(キャッシュモードに切替可能): {exc}",

        # ---- result display ----
        "result.persist_sqlite": "ログを SQLite に保存しました",
        "result.persist_cached": "結果を記録しました(キャッシュモード)",
        "result.just_decided": "✅ 意思決定を記録しました:{decision}。フロー完了、{persist_note}。",
        "result.mode_cached": "キャッシュ保底",
        "result.mode_real": "実 LLM",
        "result.tag_degraded": "⚠️ ダウングレード",
        "result.tag_ok": "✅ 正常",
        "result.mode_status": "モード:**{mode}**  |  ステータス:{tag}",

        # ---- section 2: classify / risk ----
        "sec2.heading": "2. 分類 / リスク",
        "sec2.metric_language": "言語",
        "sec2.metric_category": "分類",
        "sec2.metric_risk": "リスク",
        "sec2.metric_delta_blocker": "BLOCKER",
        "sec2.metric_delta_ok": "ok",
        "sec2.selfrag_label": "Self-RAG",
        "sec2.selfrag_insufficient": "情報不足",
        "sec2.selfrag_hint": "要人工確認",
        "sec2.metric_hits": "検索ヒット",

        # ---- section 3: retrieval ----
        "sec3.heading": "3. RAG 検索内容",
        "sec3.hit_expander": "#{i}  sim={sim}  出元:{src}",

        # ---- section 4: JA approval aid ----
        "sec4.heading": "4. 日本語承認補助(4 列照合)",
        "sec4.col1_title": "**① 原文メール / 顧客メールの日本語訳**",
        "sec4.orig_label": "原文(抜粋)",
        "sec4.email_ja_label": "顧客メール → 日本語",
        "sec4.col2_title": "**② 返信ドラフト / ドラフト日本語訳**",
        "sec4.draft_label": "返信ドラフト",
        "sec4.draft_ja_label": "ドラフト → 日本語",

        # ---- section 5: HITL ----
        "sec5.heading": "5. 人工承認 (Human-in-the-loop)",
        "sec5.decided_info": "📌 意思決定を記録済み:**{decision}**(誤操作防止のためボタンはロック中)。再承認する場合は下の「意思決定をリセット」で解除できます。",
        "sec5.reset_btn": "🔄 意思決定をリセット(再承認)",
        "sec5.highrisk_error": "🔴 高リスク:ワンクリックで送信できません。人工編集または二次確認が必須です。",
        "sec5.reasons_title": "**リスク要因**:",
        "sec5.checklist_title": "**承認前に確認推奨**:",
        "sec5.confirm_checkbox": "二次確認済み、高リスクの送信を許可します",
        "sec5.approve_btn": "✅ Approve(送信)",
        "sec5.edit_box_label": "ドラフトを編集(編集後 Edit でこの版を採用)",
        "sec5.edit_btn": "✏️ Edit(編集版を採用)",
        "sec5.reject_btn": "❌ Reject",
        "sec5.fallback_q.1": "ドラフトは補償/減免の具体的確約を避けているか?",
        "sec5.fallback_q.2": "法務/上長の二次確認が必要か?",

        # ---- section 6: timeline ----
        "sec6.heading": "6. Agent 意思決定タイムライン",
        # Timeline step display names (node -> localized). Real-run entries whose `step` is not here
        # fall back to the raw node name (English snake_case), which is acceptable for engineers.
        "step.injection_guard": "注入ガード",
        "step.language_detection": "言語検知",
        "step.classification": "分類",
        "step.routing": "ルーティング",
        "step.route": "ルーティング",
        "step.rag_retrieval": "RAG 検索",
        "step.grade_documents": "関連性評価",
        "step.draft_generation": "ドラフト生成",
        "step.translate_email_to_ja": "顧客メール日訳",
        "step.translate_draft_to_ja": "ドラフト日訳",
        "step.risk_review": "リスク審査",
        "step.human_approval": "人工承認",
        "step.save_log": "ログ保存",
        "step.conditional_edge": "条件分岐",

        # ---- section 7: final reply ----
        "sec7.heading": "7. 最終返信(人工確認後)",
        "sec7.rejected": "(Reject 済み、送信しません)",

        # ---- empty state ----
        "empty.hint": "👆 メールを選び、実行ボタンでデモ開始。まず **🟢 実行(キャッシュ保底)** でフロー全体を通すことを推奨します。",

        # ---- cached timeline note keys (dynamically localized at render) ----
        "note.cached": "キャッシュ",
        "note.cached.routing": "キャッシュ · Routing ワークフロー振分",
        "note.cached.bm25": "キャッシュ · BM25+dense ハイブリッド+RRF",
        "note.cached.self_rag_ok": "キャッシュ · Self-RAG 情報十分と確認",
        "note.cached.review_aid": "キャッシュ · 承認補助",

        # ---- domain value labels (optional display; falls back to raw) ----
        "risk.High": "高",
        "risk.Medium": "中",
        "risk.Low": "低",
        "cat.Repair": "修繕",
        "cat.Complaint": "クレーム",
        "cat.Rent": "家賃",
        "cat.Contract": "契約",
        "cat.Move-out": "退去",
        "cat.Other": "その他",
        "decision.approve": "承認(approve)",
        "decision.edit": "編集(edit)",
        "decision.reject": "却下(reject)",
    },

    # ============================ Chinese (source language) ============================
    "zh": {
        "page_title": "多语言不动产邮件客服 Agent",
        "title": "🏢 多语言不动产邮件客服 Agent",
        "page.title": "多语言不动产邮件客服 Agent",
        "caption": "LangGraph 工作流 · RAG · HITL · 多语言 · 确定性回退 · 日本物业场景",

        "sidebar.env_status": "环境状态",
        "sidebar.kb_docs": "知识库文档数",
        "sidebar.llm_mode": "LLM 模式",
        "sidebar.mode.openai": "OpenAI(真实 LLM)",
        "sidebar.mode.deterministic": "规则模式(离线)",
        "sidebar.deterministic_warn": "当前规则模式。设 OPENAI_API_KEY 可启用真实 LLM。",
        "sidebar.http_mode": "🔀 前后端分离:本 UI 经 HTTP 调用 FastAPI 后端(API_BASE_URL 已设置)。",
        "sidebar.direct_mode": "单体模式:LangGraph 在本进程内运行(未设置 API_BASE_URL)。",
        "sidebar.demo_tips_title": "演示提示",
        "sidebar.demo_tips.1": "1. 选一封保底邮件(中/英/日)或粘贴自定义",
        "sidebar.demo_tips.2": "2. 点 **运行(缓存保底)** 或 **运行(真实 LLM)**",
        "sidebar.demo_tips.3": "3. 在审批节点 Approve/Edit/Reject",
        "sidebar.demo_tips.4": "4. 查看下方决策时间线 + 日志",
        "sidebar.lang_label": "显示语言 / Language",

        "input.heading": "1. 邮件输入",
        "input.sample_label": "加载示例邮件(保底)",
        "input.uploader_label": "📎 或上传本地邮件文档(.txt / .md / .eml)",
        "input.uploader_help": "支持 .txt/.md 纯文本,以及 .eml(RFC822 邮件,自动解析标题与正文)。上传后正文载入下方框,可再编辑后运行。",
        "input.upload_parse_fail": "无法解析该文件:请用 .txt/.md(纯文本)或 .eml(邮件导出),或直接在框中粘贴。",
        "input.upload_success": "✅ 已载入「{name}」({n} 字),可在下方框编辑后点运行。",
        "input.body_label": "邮件正文(可编辑)",
        "input.eml_subject": "件名/Subject: {subject}",

        "runmode.title": "**运行模式**",
        "runmode.cached_btn": "🟢 运行(缓存保底)",
        "runmode.cached_help": "用预置快照,零网络依赖,现场必出",
        "runmode.real_btn": "🔵 运行(真实 LLM)",
        "runmode.real_help": "调 OpenAI 走完整流程;失败自动降级",
        "runmode.expected": "**期望**:语言 `{email_lang}` / 分类 `{email_cat}` / 风险 `{email_risk}`",

        "run.no_cache": "该邮件无缓存,请用真实运行。",
        "run.spinner": "Agent 运行中 ...",
        "run.exception": "运行异常(可改用缓存模式): {exc}",

        "result.persist_sqlite": "日志已落 SQLite",
        "result.persist_cached": "结果已记录(缓存模式)",
        "result.just_decided": "✅ 已记录决策:{decision}。流程完成,{persist_note}。",
        "result.mode_cached": "缓存保底",
        "result.mode_real": "真实 LLM",
        "result.tag_degraded": "⚠️ 已降级",
        "result.tag_ok": "✅ 正常",
        "result.mode_status": "模式:**{mode}**  |  状态:{tag}",

        "sec2.heading": "2. 分类 / 风险",
        "sec2.metric_language": "语言",
        "sec2.metric_category": "分类",
        "sec2.metric_risk": "风险",
        "sec2.metric_delta_blocker": "BLOCKER",
        "sec2.metric_delta_ok": "ok",
        "sec2.selfrag_label": "Self-RAG",
        "sec2.selfrag_insufficient": "信息不足",
        "sec2.selfrag_hint": "需人工核对",
        "sec2.metric_hits": "检索命中",

        "sec3.heading": "3. RAG 检索内容",
        "sec3.hit_expander": "#{i}  sim={sim}  来源:{src}",

        "sec4.heading": "4. 日语审批辅助(四列对照)",
        "sec4.col1_title": "**① 原始邮件 / 客户邮件日译**",
        "sec4.orig_label": "原文(节选)",
        "sec4.email_ja_label": "客户邮件 → 日语",
        "sec4.col2_title": "**② 回复草稿 / 草稿日译**",
        "sec4.draft_label": "回复草稿",
        "sec4.draft_ja_label": "草稿 → 日语",

        "sec5.heading": "5. 人工审批 (Human-in-the-loop)",
        "sec5.decided_info": "📌 已记录决策:**{decision}**(按钮已锁定防误覆盖)。如需重新审批,点下方「重置决策」解锁。",
        "sec5.reset_btn": "🔄 重置决策(重新审批)",
        "sec5.highrisk_error": "🔴 高风险:不能一键放行。必须人工编辑或二次确认。",
        "sec5.reasons_title": "**风险原因**:",
        "sec5.checklist_title": "**审批前建议核对**:",
        "sec5.confirm_checkbox": "我已二次确认,允许高风险放行",
        "sec5.approve_btn": "✅ Approve(发送)",
        "sec5.edit_box_label": "编辑草稿(改完点 Edit 用此版本)",
        "sec5.edit_btn": "✏️ Edit(采用编辑版)",
        "sec5.reject_btn": "❌ Reject",
        "sec5.fallback_q.1": "草稿是否避免了补偿/减免的具体承诺?",
        "sec5.fallback_q.2": "是否需要法务/上长二次复核?",

        "sec6.heading": "6. Agent 决策时间线",
        "step.injection_guard": "注入防御",
        "step.language_detection": "语言检测",
        "step.classification": "分类",
        "step.routing": "路由",
        "step.route": "路由",
        "step.rag_retrieval": "RAG 检索",
        "step.grade_documents": "相关性评级",
        "step.draft_generation": "草稿生成",
        "step.translate_email_to_ja": "客户邮件日译",
        "step.translate_draft_to_ja": "草稿日译",
        "step.risk_review": "风险审查",
        "step.human_approval": "人工审批",
        "step.save_log": "日志保存",
        "step.conditional_edge": "条件分支",

        "sec7.heading": "7. 最终回复(人工确认后)",
        "sec7.rejected": "(已 Reject,不发送)",

        "empty.hint": "👆 选一封邮件,点运行按钮开始演示。建议先用 **🟢 运行(缓存保底)** 走通流程。",

        "note.cached": "cached",
        "note.cached.routing": "cached · Routing workflow 分发",
        "note.cached.bm25": "cached · BM25+dense hybrid+RRF",
        "note.cached.self_rag_ok": "cached · Self-RAG 已确认信息充足",
        "note.cached.review_aid": "cached · 审批辅助",

        "risk.High": "高",
        "risk.Medium": "中",
        "risk.Low": "低",
        "cat.Repair": "维修",
        "cat.Complaint": "投诉",
        "cat.Rent": "租金",
        "cat.Contract": "合同",
        "cat.Move-out": "退租",
        "cat.Other": "其他",
        "decision.approve": "批准(approve)",
        "decision.edit": "编辑(edit)",
        "decision.reject": "拒绝(reject)",
    },

    # ============================ English ============================
    "en": {
        "page_title": "Multilingual Property Email Customer-Service Agent",
        "title": "🏢 Multilingual Property Email Customer-Service Agent",
        "page.title": "Multilingual Property Email Customer-Service Agent",
        "caption": "LangGraph workflow · RAG · HITL · Multilingual · Deterministic fallback · Japan property",

        "sidebar.env_status": "Environment",
        "sidebar.kb_docs": "Knowledge-base docs",
        "sidebar.llm_mode": "LLM mode",
        "sidebar.mode.openai": "OpenAI (real LLM)",
        "sidebar.mode.deterministic": "Rule mode (offline)",
        "sidebar.deterministic_warn": "Currently in rule mode. Set OPENAI_API_KEY to enable the real LLM.",
        "sidebar.http_mode": "🔀 Front/back separated: this UI calls the FastAPI backend over HTTP (API_BASE_URL is set).",
        "sidebar.direct_mode": "Monolithic mode: LangGraph runs in-process (API_BASE_URL not set).",
        "sidebar.demo_tips_title": "Demo tips",
        "sidebar.demo_tips.1": "1. Pick a fallback email (ZH/EN/JA) or paste your own",
        "sidebar.demo_tips.2": "2. Click **Run (cached)** or **Run (real LLM)**",
        "sidebar.demo_tips.3": "3. At the approval node, choose Approve / Edit / Reject",
        "sidebar.demo_tips.4": "4. Inspect the decision timeline + logs below",
        "sidebar.lang_label": "Display language / 表示言語",

        "input.heading": "1. Email input",
        "input.sample_label": "Load a sample email (fallback)",
        "input.uploader_label": "📎 Or upload a local email document (.txt / .md / .eml)",
        "input.uploader_help": "Supports .txt/.md plain text and .eml (RFC822 mail; parses subject + body automatically). After upload, the body loads into the box below and can be edited before running.",
        "input.upload_parse_fail": "Could not parse that file: use .txt/.md (plain text) or .eml (exported mail), or just paste into the box.",
        "input.upload_success": "✅ Loaded \"{name}\" ({n} chars). Edit in the box below, then click Run.",
        "input.body_label": "Email body (editable)",
        "input.eml_subject": "Subject: {subject}",

        "runmode.title": "**Run mode**",
        "runmode.cached_btn": "🟢 Run (cached fallback)",
        "runmode.cached_help": "Uses a preset snapshot, no network dependency, always works on-site",
        "runmode.real_btn": "🔵 Run (real LLM)",
        "runmode.real_help": "Calls OpenAI for the full pipeline; auto-falls-back on failure",
        "runmode.expected": "**Expected**: language `{email_lang}` / category `{email_cat}` / risk `{email_risk}`",

        "run.no_cache": "No cache for this email; please use a real run.",
        "run.spinner": "Agent running ...",
        "run.exception": "Run error (you can switch to cached mode): {exc}",

        "result.persist_sqlite": "Log saved to SQLite",
        "result.persist_cached": "Result recorded (cached mode)",
        "result.just_decided": "✅ Decision recorded: {decision}. Flow complete, {persist_note}.",
        "result.mode_cached": "cached fallback",
        "result.mode_real": "real LLM",
        "result.tag_degraded": "⚠️ degraded",
        "result.tag_ok": "✅ ok",
        "result.mode_status": "Mode:**{mode}**  |  Status:{tag}",

        "sec2.heading": "2. Classification / risk",
        "sec2.metric_language": "Language",
        "sec2.metric_category": "Category",
        "sec2.metric_risk": "Risk",
        "sec2.metric_delta_blocker": "BLOCKER",
        "sec2.metric_delta_ok": "ok",
        "sec2.selfrag_label": "Self-RAG",
        "sec2.selfrag_insufficient": "insufficient",
        "sec2.selfrag_hint": "needs human check",
        "sec2.metric_hits": "Retrieval hits",

        "sec3.heading": "3. RAG retrieval",
        "sec3.hit_expander": "#{i}  sim={sim}  source:{src}",

        "sec4.heading": "4. Japanese approval aid (four-column)",
        "sec4.col1_title": "**① Original / customer-email Japanese translation**",
        "sec4.orig_label": "Original (excerpt)",
        "sec4.email_ja_label": "Customer email → JA",
        "sec4.col2_title": "**② Reply draft / draft Japanese translation**",
        "sec4.draft_label": "Reply draft",
        "sec4.draft_ja_label": "Draft → JA",

        "sec5.heading": "5. Human approval (Human-in-the-loop)",
        "sec5.decided_info": "📌 Decision recorded:**{decision}**(buttons locked against accidental overwrite). To re-approve, unlock with \"Reset decision\" below.",
        "sec5.reset_btn": "🔄 Reset decision (re-approve)",
        "sec5.highrisk_error": "🔴 High risk: cannot one-click send. Human edit or secondary confirmation required.",
        "sec5.reasons_title": "**Risk reasons**:",
        "sec5.checklist_title": "**Recommended checks before approval**:",
        "sec5.confirm_checkbox": "I have second-confirmed; allow this high-risk send",
        "sec5.approve_btn": "✅ Approve (send)",
        "sec5.edit_box_label": "Edit draft (click Edit to adopt this version)",
        "sec5.edit_btn": "✏️ Edit (adopt edited)",
        "sec5.reject_btn": "❌ Reject",
        "sec5.fallback_q.1": "Does the draft avoid concrete compensation / waiver promises?",
        "sec5.fallback_q.2": "Does it need a secondary legal / supervisor review?",

        "sec6.heading": "6. Agent decision timeline",
        "step.injection_guard": "Injection guard",
        "step.language_detection": "Language detection",
        "step.classification": "Classification",
        "step.routing": "Routing",
        "step.route": "Routing",
        "step.rag_retrieval": "RAG retrieval",
        "step.grade_documents": "Relevance grade",
        "step.draft_generation": "Draft generation",
        "step.translate_email_to_ja": "Email → JA",
        "step.translate_draft_to_ja": "Draft → JA",
        "step.risk_review": "Risk review",
        "step.human_approval": "Human approval",
        "step.save_log": "Save log",
        "step.conditional_edge": "Conditional edge",

        "sec7.heading": "7. Final reply (after human confirmation)",
        "sec7.rejected": "(Rejected; not sent)",

        "empty.hint": "👆 Pick an email and click a run button to start. Recommended: try **🟢 Run (cached)** first to walk the whole flow.",

        "note.cached": "cached",
        "note.cached.routing": "cached · Routing workflow dispatch",
        "note.cached.bm25": "cached · BM25+dense hybrid+RRF",
        "note.cached.self_rag_ok": "cached · Self-RAG confirmed sufficient",
        "note.cached.review_aid": "cached · approval aid",

        "risk.High": "High",
        "risk.Medium": "Medium",
        "risk.Low": "Low",
        "cat.Repair": "Repair",
        "cat.Complaint": "Complaint",
        "cat.Rent": "Rent",
        "cat.Contract": "Contract",
        "cat.Move-out": "Move-out",
        "cat.Other": "Other",
        "decision.approve": "approve",
        "decision.edit": "edit",
        "decision.reject": "reject",
    },
}


def _normalize(lang: str | None) -> str:
    """Coerce a lang code to a known one (ja/zh/en), defaulting to DEFAULT_LANG."""
    if not lang:
        return DEFAULT_LANG
    lang = lang.strip().lower()
    return lang if lang in STRINGS else DEFAULT_LANG


def tr(lang: str | None, key: str, **fmt) -> str:
    """Look up `key` for `lang`, falling back to English, then to the raw key.

    The raw-key fallback is load-bearing: REAL-run timeline notes are free text from the frozen v1
    nodes (not keys), so they pass through unchanged. {fmt} placeholders are str.format-substituted
    only into the final string (a key miss with no placeholder still works).
    """
    lang = _normalize(lang)
    text = STRINGS.get(lang, {}).get(key)
    if text is None:
        text = STRINGS["en"].get(key, key)
    if fmt:
        try:
            text = text.format(**fmt)
        except (KeyError, IndexError, ValueError):
            # leave unsubstituted placeholder rather than crashing the UI render. ValueError covers a
            # template with a stray '{'/'}' (e.g. someone writes '**{bold}**' thinking it's a field);
            # KeyError/IndexError cover a real field with no value supplied.
            pass
    return text


def _lookup_or(lang: str | None, prefix: str, value: str | None, fallback: str) -> str:
    """Look up `{prefix}.{value}` in lang->en tables; return `fallback` if no entry anywhere.

    Used by the domain helpers below. Unlike tr(), a MISS returns `fallback` (the clean raw value),
    NOT the dotted key — because the caller already knows the domain value (e.g. "Critical") and
    wants it passed through verbatim when no localization is defined, never "risk.Critical".
    """
    if not value:
        return fallback
    lang = _normalize(lang)
    key = f"{prefix}.{value}"
    return STRINGS.get(lang, {}).get(key) or STRINGS["en"].get(key) or fallback


def tr_level(lang: str | None, level: str | None) -> str:
    """Localize a risk level (High/Medium/Low); unknown values pass through unchanged."""
    return _lookup_or(lang, "risk", level, level or "?")


def tr_cat(lang: str | None, category: str | None) -> str:
    """Localize a category (Repair/Complaint/...); unknown values pass through unchanged."""
    return _lookup_or(lang, "cat", category, category or "?")


def tr_decision(lang: str | None, decision: str | None) -> str:
    """Localize a HITL decision (approve/edit/reject); unknown values pass through unchanged."""
    return _lookup_or(lang, "decision", decision, decision or "")


def tr_step(lang: str | None, step: str | None) -> str:
    """Localize a timeline node name; unknown nodes fall back to the raw name (English snake_case)."""
    if not step:
        return ""
    # NOTE: do NOT use tr(lang, f"step.{step}") for the fallback — a raw tr() miss returns the
    # dotted key ("step.some_future_node"), not the clean node name. Resolve to the table directly
    # so an unknown node passes through as the raw `step` (e.g. "some_future_node"), matching how
    # real-run v1/v2 node names render when no localization is defined.
    lang = _normalize(lang)
    return STRINGS.get(lang, {}).get(f"step.{step}", step)
