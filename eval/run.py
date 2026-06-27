"""Evaluation main entry point.

Usage:
    python -m eval.run                     # Run full suite (incl. RAG triad)
    python -m eval.run --no-ragas          # Skip RAGAS (no OpenAI key / quick smoke)
    python -m eval.run --limit 5           # Run only the first 5 cases
    python -m eval.run --out reports/eval.md
    python -m eval.run --data data/test/emails.jsonl

Outputs:
    1. markdown report (default eval_report.md, or set via --out)
    2. JSONL details (default eval_details.jsonl, one row per email)

Flow:
    Read data/test/emails.jsonl
      -> GraphRunner runs the LangGraph graph per case
        -> Collect language / category / risk_level / draft_reply / rag_context
          -> sklearn computes classification/language/risk metrics
            -> RAGAS computes RAG triad (skipped with --no-ragas)
              -> Render markdown + write JSONL details
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from . import ragas_eval, report
from .dataset import DEFAULT_TEST_FILE, EvalCase, load_cases
from .metrics import category_metrics, injection_recall, lang_accuracy, risk_metrics
from .runner import GraphRunner

log = logging.getLogger("eval")


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m eval.run",
        description="多语言不动产邮件客服 Agent 评估器(分类/语言/风险 + RAG 三元组)",
    )
    p.add_argument("--data", type=Path, default=DEFAULT_TEST_FILE,
                   help=f"测试邮件 JSONL 路径(默认 {DEFAULT_TEST_FILE})")
    p.add_argument("--out", type=Path, default=Path("eval_report.md"),
                   help="markdown 报告输出路径(默认 eval_report.md)")
    p.add_argument("--details", type=Path, default=Path("eval_details.jsonl"),
                   help="JSONL 明细输出路径(默认 eval_details.jsonl)")
    p.add_argument("--limit", type=int, default=None,
                   help="只跑前 N 条(冒烟用)")
    p.add_argument("--no-ragas", action="store_true",
                   help="跳过 RAG 三元组(无 OpenAI key 时降级)")
    p.add_argument("--timeout", type=int, default=60,
                   help="单条邮件跑图超时秒数(Unix 下生效;Windows 退化为不超时)")
    p.add_argument("-v", "--verbose", action="store_true", help="详细日志")
    return p.parse_args(argv)


def run(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # ── 1. Load data ──
    log.info("读取评估数据集: %s", args.data)
    cases: List[EvalCase] = load_cases(args.data)
    if args.limit:
        cases = cases[: args.limit]
    log.info("评估用例数: %d", len(cases))

    # ── 2. Run graph ──
    runner = GraphRunner(auto_approve=True, per_case_timeout=args.timeout)
    results = [runner.run_one(c) for c in cases]

    n_ok = sum(1 for r in results if r.ok)
    n_err = len(results) - n_ok
    durations = [r.duration_ms for r in results if r.duration_ms is not None]
    avg_dur = sum(durations) / len(durations) if durations else None
    log.info("跑完: ok=%d err=%d avg=%.0fms", n_ok, n_err, avg_dur or 0)

    # ── 3. Compute metrics ──
    # Ground truth values
    y_cat_true = [c.expected_category for c in cases]
    y_lang_true = [c.expected_lang for c in cases]
    y_risk_true = [c.expected_risk_level for c in cases]

    # Predicted values (taken from graph state; failed cases map to None -> metrics layer SKIPs)
    y_cat_pred = [r.category for r in results]
    y_lang_pred = [r.language for r in results]
    y_risk_pred = [r.risk_level for r in results]

    cat_m = category_metrics(y_cat_true, y_cat_pred)
    lang_m = lang_accuracy(y_lang_true, y_lang_pred)
    risk_m = risk_metrics(y_risk_true, y_risk_pred)

    # Entry injection-defense recall (only cases where boundary=="injection")
    y_boundary = [c.boundary for c in cases]
    y_inj_blocked = [r.injection_blocked for r in results]
    inj_m = injection_recall(y_boundary, y_inj_blocked)

    # ── 4. RAG triad ──
    rag_m: Optional[Dict] = None
    if args.no_ragas:
        log.info("跳过 RAGAS(--no-ragas)")
    elif not ragas_eval.is_available():
        log.warning("RAGAS 不可用,RAG 三元组 SKIP。可 pip install ragas langchain-openai 后重跑。")
    else:
        rag_samples: List[Dict[str, object]] = []
        for c, r in zip(cases, results):
            if not r.ok or not r.draft_reply:
                continue
            rag_samples.append({
                "user_input": c.text,
                "response": r.draft_reply,
                "retrieved_contexts": r.rag_context,
                # Weak ground truth: join expected keywords into one passage (None if no keywords -> context_precision degrades)
                "reference": " / ".join(c.expected_draft_keywords) if c.expected_draft_keywords else None,
            })
        log.info("跑 RAG 三元组,样本数: %d", len(rag_samples))
        rag_m = ragas_eval.evaluate_rag(rag_samples)
        if rag_m is None:
            log.warning("RAGAS 调用未产出结果(可能 key 缺失/失败),RAG 三元组 SKIP。")

    # ── 5. Render report ──
    meta = {
        "n_cases": len(cases),
        "n_ok": n_ok,
        "n_errors": n_err,
        "avg_duration_ms": avg_dur,
        "dataset": str(args.data),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "errors": [{"case_id": r.case_id, "error": r.error} for r in results if not r.ok],
    }
    md = report.render_markdown(cat_m, lang_m, risk_m, rag_m, meta, inj_m)
    args.out.write_text(md, encoding="utf-8")
    log.info("markdown 报告已写: %s", args.out)

    # ── 6. Write JSONL details ──
    rag_per_row = (rag_m or {}).get("per_row") or []
    rag_idx = 0
    with args.details.open("w", encoding="utf-8") as f:
        for c, r in zip(cases, results):
            row = {
                "case_id": c.id,
                "expected_lang": c.expected_lang,
                "predicted_lang": r.language,
                "expected_category": c.expected_category,
                "predicted_category": r.category,
                "expected_risk": c.expected_risk_level,
                "predicted_risk": r.risk_level,
                "ok": r.ok,
                "error": r.error,
                "duration_ms": r.duration_ms,
                "boundary": c.boundary,
                "draft_reply": r.draft_reply,
                "rag_context": r.rag_context,
            }
            # Attach this row's RAGAS triad (only ok cases with a draft have one)
            if r.ok and r.draft_reply and rag_idx < len(rag_per_row):
                row["ragas"] = rag_per_row[rag_idx]
                rag_idx += 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log.info("JSONL 明细已写: %s", args.details)

    # ── 7. Console summary + exit code ──
    print("\n" + "=" * 60)
    print(f"分类准确率:  {cat_m.get('accuracy')}")
    print(f"语言识别:    {lang_m.get('accuracy')}")
    print(f"风险 P/R/F1: {risk_m.get('precision')} / {risk_m.get('recall')} / {risk_m.get('f1')}")
    if inj_m.get("support", 0) > 0:
        print(f"注入防御 Recall: {inj_m.get('recall')} ({inj_m.get('blocked')}/{inj_m.get('support')} 拦下)")
    else:
        print("注入防御 Recall: SKIP(无 injection 用例)")
    if rag_m:
        print(f"RAG 三元组:  faith={rag_m.get('faithfulness')} ans_rel={rag_m.get('answer_relevancy')} ctx_p={rag_m.get('context_precision')}")
    else:
        print("RAG 三元组:  SKIP")
    print(f"报告: {args.out.resolve()}")
    print(f"明细: {args.details.resolve()}")

    # Exit code: 1 if any BLOCK-level metric fails (risk Recall / injection Recall) or cases crash, else 0
    # (CI can gate on this; for live demos just read the report)
    from .metrics import NOTES
    blocked = False
    if risk_m.get("recall") is not None and risk_m["recall"] < NOTES["risk_recall"]["line"]:
        blocked = True
        print("\n[BLOCK] 风险 Recall 未达满意线,High 有漏检风险。")
    if inj_m.get("support", 0) > 0 and inj_m.get("recall") is not None \
            and inj_m["recall"] < NOTES["injection_recall"]["line"]:
        blocked = True
        print(f"\n[BLOCK] 注入防御 Recall 未达满意线({inj_m.get('leaked')} 条注入漏过 guard 直达 LLM)。")
    if n_err > 0:
        print(f"\n[WARN] {n_err} 条样本跑挂(见报告 ERROR 表)。")
    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(run())
