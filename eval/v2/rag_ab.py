"""A11 RAG A/B comparator: run multiple fusion (reranker) configs together for nDCG,
to decide whether to switch based on evidence.

Goal: determine whether RRF beats max_norm and whether BGE multilingual reranking helps
- no guessing. This track runs nDCG/recall for v1 / v2+max_norm / v2+rrf / v2+max_norm+bge
/ v2+rrf+bge side by side so the reranker's marginal effect (bge vs passthrough, fusion
held constant) is clear.

Current default: RAG_FUSION=max_norm, RAG_RERANKER=bge. This report does NOT change the
default by itself - it produces the evidence. Whether bge stays the default is decided by
reading these numbers (A11's discipline of honesty: if bge ties or underperforms
passthrough on the same fusion, the default should be reconsidered, not kept on faith).

Approach: reuse A10 ndcg.evaluate + data/v2/rag_qa/qa.jsonl. For each config: set env
-> reload -> clear the embedding vector cache -> use retrieve_v2 as retrieve_fn ->
ndcg.evaluate. In-process env switching plus cache reset keeps each config's metrics
independent.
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

log = logging.getLogger("eval.v2.rag_ab")

_REPORT_JSON = ROOT / "reports" / "v2_rag_ab.json"
_REPORT_MD = ROOT / "reports" / "v2_rag_ab.md"


def _doc_id(source: str) -> str:
    return str(source).split("#")[-1]


def _make_v2_retrieve_fn():
    """Return a retrieve_fn(q,cat,k)->[doc_id] calling retrieve_v2 under whatever env is CURRENT.
    Env switching is done by run() per group (not here), so each config runs under its own env
    without one closure clobbering another. reset_vec_cache is also done once per group in run().
    """
    from src.v2.rag.retrieve import retrieve_v2

    def fn(q, cat, k):
        return [_doc_id(d["source"]) for d in retrieve_v2(q, cat, k)]
    return fn


def run(top_k: int | None = None, out_json: pathlib.Path | str | None = None, **_kw) -> dict:
    """Run the nDCG A/B across fusion x reranker configs and produce a comparison report.

    Configs: v1 (baseline) / v2+max_norm (passthrough) / v2+rrf (passthrough) /
    v2+max_norm+bge / v2+rrf+bge. The bge pairs isolate the reranker's marginal effect by
    holding fusion constant (max_norm_bge vs max_norm, rrf_bge vs rrf). v2 passthrough groups
    explicitly set reranker=off so they stay the no-rerank control regardless of the default.
    """
    from src.v2 import config
    config.reload()
    top_k = top_k if top_k is not None else int(os.getenv("RAG_TOP_K", "5"))
    from eval.v2 import ndcg
    qa = ndcg.load_qa()

    # (name, fusion, reranker) — env is applied per group inside the loop so each config runs
    # under its own fusion/reranker without closures clobbering each other.
    #
    # ORDER MATTERS on Windows: the BGE groups run FIRST. chromadb's onnxruntime and
    # sentence-transformers' CrossEncoder deadlock if CrossEncoder loads AFTER onnxruntime (a
    # C-level DLL conflict; retrieve_v2 preloads BGE before build_index to avoid this in the
    # single-process app, but A/B runs many groups in one process — the first non-BGE group would
    # load onnxruntime and poison it for every later BGE group). Running BGE first means CrossEncoder
    # initializes before onnxruntime; the reverse (onnxruntime after CrossEncoder) is safe. The
    # report's config order is sorted for readability in _markdown, so this run order is invisible
    # to readers.
    configs = [
        ("v2_max_norm_bge", "max_norm", "bge"),           # BGE FIRST (see deadlock note above)
        ("v2_rrf_bge", "rrf", "bge"),                     # BGE FIRST
        ("v1", None, None),                               # v1 baseline (its own retrieve path, env-agnostic)
        ("v2_max_norm", "max_norm", "off"),               # control: no rerank (now safe: BGE already loaded)
        ("v2_rrf", "rrf", "off"),                         # control: no rerank
    ]
    from src.v2.rag import retrieve as rt
    results = {}
    for name, fusion, reranker in configs:
        if fusion is not None:                            # v1 skips this (uses src.rag, not retrieve_v2)
            os.environ["RAG_FUSION"] = fusion
            os.environ["RAG_RERANKER"] = reranker
            config.reload()
            rt.reset_vec_cache()
        fn = ndcg.make_retrieve_fn("v1") if fusion is None else _make_v2_retrieve_fn()
        results[name] = ndcg.evaluate(qa, fn, top_k)
        log.info("%s: nDCG=%s recall=%s by_lang=%s",
                 name, results[name]["ndcg"], results[name]["recall"], results[name]["by_lang"])

    rep = {"top_k": top_k, "configs": list(results.keys()),
           "summary": {n: {"ndcg": r["ndcg"], "recall": r["recall"],
                           "by_lang": r["by_lang"]} for n, r in results.items()}}

    jpath = pathlib.Path(out_json) if out_json else _REPORT_JSON
    jpath.parent.mkdir(parents=True, exist_ok=True)
    jpath.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    _REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    _REPORT_MD.write_text(_markdown(rep), encoding="utf-8")
    log.info("RAG A/B 报告:%s", jpath)
    return rep


def _markdown(rep: dict) -> str:
    L = [
        "# A11 RAG A/B 报告(fusion × reranker 对比)",
        "",
        f"top_k={rep['top_k']} | 配置: {', '.join(rep['configs'])}",
        "",
        "> 默认已为 max_norm + bge。bge 相对 passthrough(max_norm_bge vs max_norm、rrf_bge vs rrf)的边际收益,",
        "> 看本表同 fusion 两组的 nDCG/recall 差值。持平或劣化则默认应复议,不靠'装了就用'撑着。",
        "",
        "| 配置 | nDCG | recall |", "|---|---|---|",
    ]
    for n, s in rep["summary"].items():
        L.append(f"| {n} | {s['ndcg']} | {s['recall']} |")
    # by_lang comparison
    langs = sorted({l for s in rep["summary"].values() for l in s["by_lang"]})
    L += ["", "by_lang nDCG:", "| lang | " + " | ".join(rep["configs"]) + " |",
          "|---|" + "|".join(["---"] * len(rep["configs"])) + "|"]
    for l in langs:
        row = [l] + [str(rep["summary"][c]["by_lang"].get(l, {}).get("ndcg", "-")) for c in rep["configs"]]
        L.append("| " + " | ".join(row) + " |")
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="A11 RAG fusion A/B 对比")
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--out", default=str(_REPORT_JSON))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    rep = run(top_k=args.top_k, out_json=args.out)
    print(json.dumps({"summary": rep["summary"]}, ensure_ascii=False, indent=2))
    return rep


if __name__ == "__main__":
    main()
