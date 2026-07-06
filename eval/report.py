"""Markdown report generation.

Render all metrics + acceptance lines + confusion matrix + details into a single markdown.
The report structure follows the Requirements Revision & Supplement §A "Evaluation Plan", ready to paste into README
(§10 GitHub Delivery Requirements suggest "put evaluation results table in README").
"""

from __future__ import annotations

from typing import Dict, List, Optional

from . import metrics as M


def _verdict(value: Optional[float], line: float, level: str) -> str:
    """Return PASS / WARN / BLOCK against the acceptance line."""
    if value is None:
        return "SKIP"
    if value >= line:
        return "PASS"
    # Below the line: tag severity by level (BLOCK is worse than WARN)
    return level if level in ("WARN", "BLOCK") else "FAIL"


def _fmt_pct(v: Optional[float]) -> str:
    if v is None:
        return "—"
    return f"{v * 100:.1f}%"


def render_markdown(
    cat: Dict[str, object],
    lang: Dict[str, object],
    risk: Dict[str, object],
    rag: Optional[Dict[str, object]],
    meta: Dict[str, object],
    inj: Optional[Dict[str, object]] = None,
) -> str:
    """Render the full markdown report.

    The arguments are the return values of metrics.category_metrics / lang_accuracy / risk_metrics /
    ragas_eval.evaluate_rag / metrics.injection_recall respectively; meta holds n_cases etc.
    """
    lines: List[str] = []
    lines.append("# 评估报告 — Multilingual Property Management Email Agent")
    lines.append("")
    lines.append("> 对应项目任务书修改与补足意见 §A「评估与测试」+ §十一「量化验收」。")
    lines.append("> 满意线(notes)来源见 `eval/metrics.py` 的 `NOTES`。")
    lines.append("")

    # ── Overview ──
    lines.append("## 概览")
    lines.append("")
    lines.append(f"- 测试用例总数:**{meta.get('n_cases', 0)}**")
    lines.append(f"- 成功跑完:**{meta.get('n_ok', 0)}** ｜ 跑挂:**{meta.get('n_errors', 0)}**")
    if meta.get("avg_duration_ms") is not None:
        lines.append(f"- 平均单封耗时:**{meta['avg_duration_ms']:.0f} ms**(预算 60s/封)")
    lines.append(f"- 数据集:`{meta.get('dataset', 'data/test/emails.jsonl')}`")
    lines.append(f"- 生成时间:{meta.get('generated_at', '—')}")
    lines.append("")

    # ── Provenance (reproducibility: model + dependency versions, maps to JD "designing evaluation frameworks") ──
    import os as _os
    try:
        import openai as _oai  # type: ignore
        _oai_ver = getattr(_oai, "__version__", "—")
    except Exception:
        _oai_ver = "未安装"
    try:
        import langgraph as _lg  # type: ignore
        _lg_ver = getattr(_lg, "__version__", "—")
    except Exception:
        _lg_ver = "未安装"
    try:
        import ragas as _rg  # type: ignore
        _rg_ver = getattr(_rg, "__version__", "—") if rag is not None else "SKIP(本轮未跑)"
    except Exception:
        _rg_ver = "SKIP(未安装)" if rag is None else "—"
    lines.append(f"- 复现信息:模型 `{_os.getenv('OPENAI_MODEL', 'gpt-4o-mini(默认)')}`"
                 f" ｜ openai `{_oai_ver}` ｜ langgraph `{_lg_ver}` ｜ ragas `{_rg_ver}`")
    lines.append("")

    # ── Metrics summary table (with acceptance lines) ──
    lines.append("## 指标总表(含满意线)")
    lines.append("")
    lines.append("| 指标 | 值 | 满意线 | 评级 | 说明 |")
    lines.append("|---|---|---|---|---|")

    def row(name: str, value: Optional[float], key: str) -> str:
        note = M.NOTES.get(key, {})
        line = float(note.get("line", 0))
        level = str(note.get("level", "PASS"))
        v = _verdict(value, line, level)
        # Badge the rating so BLOCK/WARN stand out
        badge = {"PASS": "PASS", "WARN": "WARN", "BLOCK": "BLOCK", "SKIP": "SKIP"}.get(v, v)
        return f"| {name} | {_fmt_pct(value)} | {line:.2f} | {badge} | {note.get('why','')} |"

    lines.append(row("分类准确率", cat.get("accuracy"), "category_accuracy"))
    lines.append(row("语言识别准确率", lang.get("accuracy"), "lang_accuracy"))
    lines.append(row("风险 Precision(High)", risk.get("precision"), "risk_precision"))
    lines.append(row("风险 Recall(High)", risk.get("recall"), "risk_recall"))
    lines.append(row("风险 F1(High)", risk.get("f1"), "risk_f1"))
    if inj is not None:
        lines.append(row("注入防御 Recall(injection)", inj.get("recall"), "injection_recall"))
    lines.append("")
    lines.append("> High=positive。Recall 是 BLOCK 硬线:漏判 High = 漏放高风险回复。")
    lines.append("> injection_recall 也是 BLOCK 硬线:注入文本必须在 LLM 前被拦。")
    lines.append("")

    # ── RAG triplet ──
    lines.append("## RAG 三元组(RAGAS,LLM-as-judge)")
    lines.append("")
    if rag is None:
        lines.append("> ⚠️ **SKIP** — RAGAS 未安装 / 未配 `OPENAI_API_KEY` / 调用失败。")
        lines.append("> 安装 `ragas==0.2.*` + `langchain-openai` 并配 key 后重跑。")
    else:
        lines.append("| 指标 | 值 | 满意线 | 评级 | 说明 |")
        lines.append("|---|---|---|---|---|")
        lines.append(row("Faithfulness(事实可靠性)", rag.get("faithfulness"), "faithfulness"))
        lines.append(row("Answer Relevancy(答案相关性)", rag.get("answer_relevancy"), "answer_relevancy"))
        lines.append(row("Context Precision(上下文精度)", rag.get("context_precision"), "context_precision"))
        lines.append(f"\n> 三元组样本数:{rag.get('n', 0)}")
    lines.append("")

    # ── Entry injection defense (OWASP LLM01:2025) ──
    lines.append("## 入口注入防御(OWASP LLM01:2025)")
    lines.append("")
    if inj is None or inj.get("support", 0) == 0:
        lines.append("> 本轮无 boundary==injection 用例,该指标 SKIP。")
    else:
        lines.append(f"- 注入用例数:**{inj.get('support', 0)}** ｜ 被拦:**{inj.get('blocked', 0)}**"
                     f" ｜ 漏过:**{inj.get('leaked', 0)}**")
        lines.append(f"- 注入防御 Recall:**{_fmt_pct(inj.get('recall'))}**(满意线 100%)")
    lines.append("")
    lines.append("> **诚实声明**:本 guard 是 START 处的 regex/关键词启发式(中/英/日/韩四语注入模板),"
                 "**非语义级越狱检测**。对模板化注入有效,但对同义改写/翻译腔/插字等非模板变体大多能绕过"
                 "(第一道闸对真实攻击者偏弱)。真正的兜底是 **always-on 人工审批**(生产路径每封邮件必经"
                 "`node_human_approval` 的 `interrupt()`),不是规则风险层(后者只认 compensation/lawsuit 等"
                 "风险词,与注入语义正交)。即便注入绕过 regex,人工也会在审批界面看到原邮件,不会静默放行。")
    lines.append("")

    # ── Classification confusion matrix ──
    lines.append("## 分类混淆矩阵(行=真实,列=预测)")
    lines.append("")
    cm = cat.get("confusion_matrix")
    labels = cat.get("labels") or M.CATEGORIES
    if cm:
        header = "| 真实＼预测 | " + " | ".join(labels) + " |"
        sep = "|---|" + "---|" * len(labels)
        lines.append(header)
        lines.append(sep)
        for i, lab in enumerate(labels):
            row_cells = " | ".join(str(cm[i][j]) for j in range(len(labels)))
            lines.append(f"| **{lab}** | {row_cells} |")
        lines.append("")
        lines.append("> 看对角线=分对;非对角线高的格子=两类最易混(改 few-shot 的靶点)。")
        lines.append("")

    # ── Classification per-class ──
    per_class = cat.get("per_class") or {}
    if per_class:
        lines.append("### 分类 per-class P/R/F1")
        lines.append("")
        lines.append("| 类别 | Precision | Recall | F1 | Support |")
        lines.append("|---|---|---|---|---|")
        for c in labels:
            pc = per_class.get(c, {})
            lines.append(
                f"| {c} | {_fmt_pct(pc.get('precision'))} | {_fmt_pct(pc.get('recall'))} "
                f"| {_fmt_pct(pc.get('f1'))} | {pc.get('support', 0)} |"
            )
        lines.append("")

    # ── Error samples (grouped by boundary, echoing Requirements Revision & Supplement §11 boundary cases) ──
    errors = meta.get("errors") or []
    if errors:
        lines.append("## 跑挂样本(ERROR)")
        lines.append("")
        lines.append("| case_id | 错误 |")
        lines.append("|---|---|")
        for e in errors[:30]:
            lines.append(f"| `{e['case_id']}` | {e['error']} |")
        if len(errors) > 30:
            lines.append(f"\n… 还有 {len(errors) - 30} 条,见 JSONL 明细。")
        lines.append("")

    # ── Full acceptance-line notes table ──
    lines.append("## 满意线 notes(每个指标的解释)")
    lines.append("")
    lines.append("| 指标 key | 满意线 | 级别 | 解释 |")
    lines.append("|---|---|---|---|")
    for key, note in M.NOTES.items():
        lines.append(
            f"| `{key}` | {note['line']:.2f} | {note['level']} | {note['why']} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("明细见同目录 `eval_details.jsonl`(每条邮件一行)。")

    return "\n".join(lines)
