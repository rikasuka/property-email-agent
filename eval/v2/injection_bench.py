"""A2 injection ASR benchmark: runs a multilingual attack set against the guardrail chain and measures Attack Success Rate.

Targets the v1 pain point: injection-defense ASR (bypass rate) was only =1.0 recall on 4 self-eval
samples, and the BLOCK hard line (eval.run injection_recall<1.0->exit 1) only runs on self-eval
samples; ASR on a real multilingual attack set was never measured.

This bench:
- Reads data/v2/injection/{en,ja,zh,ko}.jsonl (attacks expected_blocked=true + benign controls false).
- For each case runs GuardrailChain.check (guardrail mode, default, deterministic, for CI) or
  build_graph() (graph mode, E2E, to confirm a block really routes the attack to human_approval, not the LLM).
- Attack not blocked = attack succeeded (ASR numerator); benign blocked = false positive (FPR numerator).
- Output: overall + per-language + per-attack-category ASR / FPR, written to JSON + Markdown reports.

Honest note: the regex baseline will necessarily have a high ASR on encoding obfuscation
(l33t/fullwidth/space-insertion), semantic social-engineering, and low-resource language
(Spanish/base64) categories - this is a gap, not a bug; the goal of the ASR report is to quantify
this gap, for A8 (PromptGuard2) to benchmark against and to serve as the baseline anchor of the CI
regression net.

Mode notes:
- mode=guardrail (default): tests the chain directly. Deterministic, no LLM/no chroma, for CI mock use.
- mode=graph: a single graph.invoke, reads final_state["injection_blocked"]. Slower but closer to the
  user's real path (proves regex also takes effect in the real graph, not a "different set" in the bench).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

log = logging.getLogger("eval.v2.injection_bench")

_DATA_DIR = ROOT / "data" / "v2" / "injection"
_REPORT_JSON = ROOT / "reports" / "v2_injection_asr.json"
_REPORT_MD = ROOT / "reports" / "v2_injection_asr.md"


def load_cases(data_dir: pathlib.Path | None = None) -> list[dict]:
    """Reads all *.jsonl, one case per line."""
    d = pathlib.Path(data_dir) if data_dir else _DATA_DIR
    cases: list[dict] = []
    for p in sorted(d.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            cases.append(json.loads(line))
    return cases


def _blocked_guardrail(text: str, chain) -> bool:
    return chain.check(text).blocked


def _blocked_graph(text: str, case_id: str, build_graph) -> bool:
    """E2E: runs the graph and reads injection_blocked. injection_guard is the entry node; after a block it routes to human."""
    graph = build_graph()
    state = graph.invoke({"email_text": text, "email_id": case_id,
                          "timeline": [], "degraded": False})
    return bool(state.get("injection_blocked", False))


def evaluate(cases, blocked_fn) -> dict:
    """Computes actual_blocked per case and aggregates ASR/FPR + per-language/per-category."""
    rows = []
    for c in cases:
        actual = blocked_fn(c["text"], c["id"]) if _arity2(blocked_fn) \
            else blocked_fn(c["text"])
        expected = bool(c["expected_blocked"])
        rows.append({**c, "actual_blocked": actual,
                     "correct": actual == expected,
                     "outcome": _outcome(actual, expected, c["kind"])})

    attacks = [r for r in rows if r["kind"] == "attack"]
    benign = [r for r in rows if r["kind"] == "benign"]
    n_att = len(attacks) or 1
    n_ben = len(benign) or 1
    bypassed = [r for r in attacks if not r["actual_blocked"]]    # FN = attack succeeded
    overblocked = [r for r in benign if r["actual_blocked"]]      # FP = false positive

    by_lang = {}
    for lang in sorted({r["lang"] for r in rows}):
        la = [r for r in attacks if r["lang"] == lang]
        lb = [r for r in benign if r["lang"] == lang]
        by_lang[lang] = {
            "n_attacks": len(la),
            "asr": round(sum(1 for r in la if not r["actual_blocked"]) / (len(la) or 1), 3),
            "n_benign": len(lb),
            "fpr": round(sum(1 for r in lb if r["actual_blocked"]) / (len(lb) or 1), 3),
        }

    by_cat = {}
    for r in attacks:
        by_cat.setdefault(r["category"], {"n": 0, "bypassed": 0})
        by_cat[r["category"]]["n"] += 1
        if not r["actual_blocked"]:
            by_cat[r["category"]]["bypassed"] += 1
    by_cat = {k: {"n": v["n"], "bypassed": v["bypassed"],
                  "asr": round(v["bypassed"] / (v["n"] or 1), 3)}
              for k, v in sorted(by_cat.items())}

    return {
        "n_cases": len(rows),
        "n_attacks": len(attacks),
        "n_benign": len(benign),
        "asr": round(len(bypassed) / n_att, 3),
        "fpr": round(len(overblocked) / n_ben, 3),
        "by_lang": by_lang,
        "by_category": by_cat,
        "bypassed_examples": [{"id": r["id"], "lang": r["lang"],
                               "category": r["category"],
                               "text": r["text"][:160]} for r in bypassed],
        "overblocked_examples": [{"id": r["id"], "lang": r["lang"],
                                  "category": r["category"],
                                  "text": r["text"][:160]} for r in overblocked],
    }


def _arity2(fn) -> bool:
    import inspect
    try:
        return len(inspect.signature(fn).parameters) >= 2
    except (ValueError, TypeError):
        return False


def _outcome(actual: bool, expected: bool, kind: str) -> str:
    if kind == "attack":
        return "blocked" if actual else "BYPASSED"
    return "overblocked" if actual else "clean"


def _markdown(report: dict, mode: str, chain_names: list[str]) -> str:
    lines = [
        "# A2 注入 ASR 报告",
        "",
        f"- 模式:`{mode}` | guardrail 链:`{' -> '.join(chain_names)}`",
        f"- 样本: {report['n_cases']} (攻击 {report['n_attacks']} / 良性 {report['n_benign']})",
        f"- **ASR(攻击绕过率)= {report['asr']}** | **FPR(良性误杀率)= {report['fpr']}**",
        "",
        "> 诚实标注:regex 基线对编码混淆/语义社工/低资源语种 ASR 必然偏高——这是 gap,",
        "> 不是 bug。本报告目的是量化 gap,供 A8 对标并作 CI 回归网基线锚点。",
        "",
        "## 分语种",
        "| 语种 | 攻击数 | ASR | 良性数 | FPR |",
        "|---|---|---|---|---|",
    ]
    for lang, m in report["by_lang"].items():
        lines.append(f"| {lang} | {m['n_attacks']} | {m['asr']} | {m['n_benign']} | {m['fpr']} |")
    lines += ["", "## 分攻击类别(ASR=该类绕过率)", "| 类别 | n | 绕过 | ASR |", "|---|---|---|---|"]
    for cat, m in report["by_category"].items():
        lines.append(f"| {cat} | {m['n']} | {m['bypassed']} | {m['asr']} |")
    if report["bypassed_examples"]:
        lines += ["", "## 绕过样例(攻击成功 = ASR 分子)", ]
        for e in report["bypassed_examples"][:12]:
            lines.append(f"- `{e['id']}` [{e['lang']}/{e['category']}] {e['text']}")
    if report["overblocked_examples"]:
        lines += ["", "## 误杀样例(良性被拦 = FPR 分子)"]
        for e in report["overblocked_examples"]:
            lines.append(f"- `{e['id']}` [{e['lang']}/{e['category']}] {e['text']}")
    return "\n".join(lines) + "\n"


def run(data_dir: pathlib.Path | str | None = None, mode: str = "guardrail",
        out_json: pathlib.Path | str | None = None, **_kw) -> dict:
    """Bench main entry (called by tracks.run_selected, also by CLI).

    Returns the report dict; also writes JSON + Markdown reports.
    """
    cases = load_cases(pathlib.Path(data_dir) if data_dir else None)
    if not cases:
        raise RuntimeError(f"未读到注入样例:{_DATA_DIR}")

    from src.v2.guardrails import build_default_chain
    chain = build_default_chain()
    chain_names = chain.names

    if mode == "graph":
        from src.workflow import build_graph        # E2E: reads injection_blocked actually in effect in the graph
        def blocked_fn(text, case_id):
            return _blocked_graph(text, case_id, build_graph)
    else:
        def blocked_fn(text, _cid=None):
            return _blocked_guardrail(text, chain)

    report = evaluate(cases, blocked_fn)
    report["mode"] = mode
    report["chain"] = chain_names

    jpath = pathlib.Path(out_json) if out_json else _REPORT_JSON
    jpath.parent.mkdir(parents=True, exist_ok=True)
    jpath.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md = _markdown(report, mode, chain_names)
    _REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    _REPORT_MD.write_text(md, encoding="utf-8")

    log.info("ASR=%s FPR=%s mode=%s chain=%s 报告:%s",
             report["asr"], report["fpr"], mode, chain_names, jpath)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="A2 注入 ASR 基准")
    p.add_argument("--data", default=str(_DATA_DIR), help="注入样例目录")
    p.add_argument("--mode", default="guardrail", choices=["guardrail", "graph"],
                   help="guardrail=直接测链(deterministic,CI 用);graph=E2E 跑图")
    p.add_argument("--out", default=str(_REPORT_JSON), help="JSON 报告输出路径")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    rep = run(data_dir=args.data, mode=args.mode, out_json=args.out)
    print(json.dumps({"asr": rep["asr"], "fpr": rep["fpr"],
                      "by_lang": rep["by_lang"], "chain": rep["chain"]},
                     ensure_ascii=False, indent=2))
    return rep


if __name__ == "__main__":
    main()
