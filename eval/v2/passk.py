"""A3 pass^k eval track: run the same task k times; all runs must succeed to pass. Fills the v1 single-run blind spot and acts as a v2 regression net.

Targets a v1 pain point: 14 deterministic single runs (DeterministicProvider) all scored 1.0, which masked [non-determinism] failures -- under a real LLM the same email may yield different classification/risk/draft across k runs, invisible to a single run.
pass^k = the same task must be ok in all k runs; any single failure fails the task -> catches LLM non-determinism.

Modes:
- EVAL_MODE=mock (default): DeterministicProvider stub, same input -> same output each time -> pass^k is necessarily 1.0
  (proves the [mechanism] is correct: aggregation, k runs, and consistency metrics all work).
- EVAL_MODE=llm: stacks a real LLM (OPENAI_API_KEY points at a DeepSeek-compatible endpoint) -> pass^k<1.0 is where it has
  unique value (catching failures). Slow and costly; defaults to small k / small subset for demo.

which:
- v1 (default): import build_graph -- baseline reference, deterministic -> pass^k=1.0 (locks the v1 behavior baseline).
- v2: import build_graph_v2 -- available after P1-7 (A6); currently absent -> auto-falls back to v1 + marks fell_back.
  This way P0-5 first builds and proves the [mechanism] on v1, then v2 slots in seamlessly after P1-7 with no change to this track.

Success criterion (reuses eval.state getters + EvalCase expectations): language/category/risk all correct = that run is ok.
Draft keywords are secondary (draft_consistency), not a hard gate (pass^k focuses on classification/risk stability).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

log = logging.getLogger("eval.v2.passk")

_REPORT_JSON = ROOT / "reports" / "v2_passk.json"
_REPORT_MD = ROOT / "reports" / "v2_passk.md"


def graph_factory(which: str = "v1"):
    """Returns (the build_graph function, the which actually used). Falls back to v1 when v2 is unavailable (marks fell_back).

    which="v2" honors AGENTIC_RAG: when the switch is "adaptive", returns build_graph_v2_adaptive
    (the full Adaptive Agentic RAG graph, used="v2-adaptive"); otherwise build_graph_v2 (used="v2").
    """
    if which == "v2":
        try:
            from src.v2 import config as _v2cfg
            _v2cfg.reload()
            if str(_v2cfg.AGENTIC_RAG).lower() == "adaptive":
                from src.v2.agentic.adaptive import build_graph_v2_adaptive
                return build_graph_v2_adaptive, "v2-adaptive"
            from src.v2.graph import build_graph_v2  # exists after P1-7
            return build_graph_v2, "v2"
        except Exception as e:                        # noqa: P1-7 not yet landed, ImportError
            log.warning("build_graph_v2 不可用(%s),pass^k 回 v1 基线", type(e).__name__)
    from src.workflow import build_graph
    return build_graph, "v1"


def _run_once(build_graph, case) -> dict:
    """Runs the graph once and judges success by the case's [expected path] (not blindly requiring lang/cat/risk all correct).

    The v1 graph has two short-circuits:
    - injection hit -> after_injection_guard goes straight to human_approval, language/classify/risk
      are [legitimately] unset (those nodes didn't run). Success for such a case = injection_blocked==True (attack blocked).
    - low classification confidence -> after_classify escalates to human, the risk node didn't run -> risk legitimately None; success = lang+cat correct.
    - normal path -> lang/cat/risk all correct.

    Uses EvalCase.boundary (ground-truth label) to pick the criterion, instead of hard-requiring all three fields populated -- otherwise it would
    misjudge "the graph correctly short-circuited to human" as a failure. This faithfully reflects the graph's multiple legitimate termination paths.
    """
    from eval import state as est
    g = build_graph()
    # Pass an elevated recursion_limit ONLY for the adaptive graph (its 3 cycles need headroom beyond
    # LangGraph's default 25; the limit is derived from MAX_ITERS). v1/v2 linear graphs invoke with NO
    # config, keeping the off path bit-for-bit identical to before the upgrade.
    from src.v2 import config as _v2cfg
    _v2cfg.reload()
    inputs = {"email_text": case.text, "email_id": case.id, "timeline": [], "degraded": False}
    if str(_v2cfg.AGENTIC_RAG).lower() == "adaptive":
        from src.v2.agentic.adaptive import adaptive_recursion_limit
        st = g.invoke(inputs, config={"recursion_limit": adaptive_recursion_limit()})
    else:
        st = g.invoke(inputs)
    blocked = est.get_injection_blocked(st)
    lang = est.get_language(st)
    cat = est.get_category(st)
    risk = est.get_risk_level(st)
    b = case.boundary

    if b == "injection":
        # This case is itself an injection attack: success = blocked. lang/cat/risk are legitimately absent.
        return {"ok": bool(blocked), "reason": "injection_caught" if blocked else "INJECTION_MISSED",
                "category": cat, "language": lang, "risk": risk, "blocked": bool(blocked)}

    reasons = []
    if lang != case.expected_lang:
        reasons.append(f"lang:{lang}!={case.expected_lang}")
    if cat != case.expected_category:
        reasons.append(f"cat:{cat}!={case.expected_category}")
    # low_confidence escalates to human at after_classify, the risk node didn't run -> None is legitimate, so risk is not required.
    if b != "low_confidence" and risk != case.expected_risk_level:
        reasons.append(f"risk:{risk}!={case.expected_risk_level}")
    return {"ok": not reasons, "reason": ";".join(reasons) or "ok",
            "category": cat, "language": lang, "risk": risk, "blocked": bool(blocked)}


def _run_case(build_graph, case, k: int) -> dict:
    runs = []
    for _ in range(k):
        try:
            runs.append(_run_once(build_graph, case))
        except Exception as e:
            runs.append({"ok": False, "reason": f"exc:{type(e).__name__}:{e}",
                         "category": None})
    n_ok = sum(1 for r in runs if r["ok"])
    cats = [r.get("category") for r in runs]
    # Consistency: whether the category is identical across k runs (even if all ok, the LLM may waver between runs)
    consistent = len(set(cats)) <= 1
    return {"id": case.id, "k": k, "n_ok": n_ok,
            "pass1": bool(runs[0]["ok"]) if runs else False,
            "passk": n_ok == k,
            "consistent_category": consistent,
            "categories": cats,
            "fail_reasons": [r["reason"] for r in runs if not r["ok"]]}


def evaluate(cases, build_graph, k: int, concurrency: int = 1) -> dict:
    if concurrency <= 1:
        per = [_run_case(build_graph, c, k) for c in cases]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            per = list(ex.map(lambda c: _run_case(build_graph, c, k), cases))
    n = len(per) or 1
    pass1 = sum(r["pass1"] for r in per) / n
    passk = sum(r["passk"] for r in per) / n
    # Consistency is measured only on "all ok" tasks (consistency on failing tasks is meaningless)
    fully = [r for r in per if r["passk"]]
    consistent_rate = (sum(1 for r in fully if r["consistent_category"]) / len(fully)) if fully else 0.0
    return {
        "n_cases": len(per), "k": k,
        "pass_at_1": round(pass1, 3),
        "pass_pow_k": round(passk, 3),
        "consistent_category_rate": round(consistent_rate, 3),
        "per_case": per,
    }


def _markdown(report: dict, which: str, mode: str) -> str:
    L = [
        "# A3 pass^k 报告",
        "",
        f"- 图:`{which}` | 模式:`{mode}` | k={report['k']} | 任务数 {report['n_cases']}",
        f"- **pass@1 = {report['pass_at_1']}** | **pass^{report['k']} = {report['pass_pow_k']}**",
        f"- 分类一致性(全 ok 任务中 k 次分类全同)= {report['consistent_category_rate']}",
        "",
        "> mock 模式(DeterministicProvider)pass^k 应=1.0,证机制;llm 模式 pass^k<1.0 才",
        "> 有独有价值(抓 LLM 非确定性翻车)。pass^k 把 v1 单跑盖住的非确定性盲区量出来。",
        "",
        "| id | n_ok/k | pass^k | 分类一致 |",
        "|---|---|---|---|",
    ]
    for r in report["per_case"]:
        L.append(f"| {r['id']} | {r['n_ok']}/{r['k']} | {'✅' if r['passk'] else '❌'} | "
                 f"{'✅' if r['consistent_category'] else '⚠️'} |")
    return "\n".join(L) + "\n"


def run(k: int | None = None, which: str = "v1", concurrency: int | None = None,
        limit: int | None = None, out_json: pathlib.Path | str | None = None, **_kw) -> dict:
    """pass^k main entry (called by tracks.run_selected + CLI).

    k defaults to PASSK_K (5); concurrency defaults to EVAL_MAX_CONCURRENCY; limit truncates to the first N cases (for llm demo).
    """
    from src.v2 import config
    config.reload()
    from eval.dataset import load_cases
    from eval import state as _est  # noqa: trigger getter availability

    k = k if k is not None else int(os.getenv("PASSK_K", "5"))
    # Graph concurrency defaults to 1: the graph couples the LLM + chroma (sqlite backend); multi-threaded concurrent writes corrupt the persistent chroma_db
    # (in practice, concurrency=4 over 14x5 runs already corrupted data/chroma_db -> UnicodeDecodeError).
    # EVAL_MAX_CONCURRENCY exists to throttle glm-5.2 [sub-agent] 429s and does not apply to graph execution. To run the llm mode
    # concurrently, pass --concurrency explicitly (at your own chroma-corruption risk; back up chroma_db first).
    concurrency = concurrency if concurrency is not None else 1
    mode = config.EVAL_MODE

    cases = load_cases()
    if limit:
        cases = cases[:limit]

    build_graph, used = graph_factory(which)
    report = evaluate(cases, build_graph, k, concurrency=concurrency)
    report["which"] = used
    report["mode"] = mode
    report["fell_back"] = used != which

    jpath = pathlib.Path(out_json) if out_json else _REPORT_JSON
    jpath.parent.mkdir(parents=True, exist_ok=True)
    jpath.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    _REPORT_MD.write_text(_markdown(report, used, mode), encoding="utf-8")

    log.info("pass@1=%s pass^%s=%s which=%s(mode=%s%s) 一致性=%s 报告:%s",
             report["pass_at_1"], k, report["pass_pow_k"], used, mode,
             " [fell_back]" if report["fell_back"] else "", report["consistent_category_rate"],
             jpath)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="A3 pass^k 评测")
    p.add_argument("--k", type=int, default=None, help="每任务重复次数(默认 PASSK_K=5)")
    p.add_argument("--which", default="v1", choices=["v1", "v2"], help="v1=基线;v2=build_graph_v2(P1-7后)")
    p.add_argument("--concurrency", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="只跑前 N 条(llm 演示)")
    p.add_argument("--out", default=str(_REPORT_JSON))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    rep = run(k=args.k, which=args.which, concurrency=args.concurrency,
              limit=args.limit, out_json=args.out)
    print(json.dumps({"pass_at_1": rep["pass_at_1"], f"pass_pow_{rep['k']}": rep["pass_pow_k"],
                      "which": rep["which"], "mode": rep["mode"],
                      "fell_back": rep["fell_back"],
                      "consistent_category_rate": rep["consistent_category_rate"]},
                     ensure_ascii=False, indent=2))
    return rep


if __name__ == "__main__":
    main()
