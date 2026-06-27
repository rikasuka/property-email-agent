"""A10 nDCG / recall RAG evaluation track (annotation + ranking only, no LLM judge).

Addresses v1 pain point: RAG quality unquantified (v1 RAGAS had no key and was
SKIP'd, effectively un-evaluated). nDCG/recall@k only needs [human relevance
annotation + retrieval ranking] — no LLM judge, no key — turning "is the RAG good?"
from gut-feel into numbers. The baseline first proves v1 multilingual recall is poor
(en-ja cross-lingual, ko->ja especially hard; v1 embedding is en-only, leaning on
BM25 for CJK fallback), giving A1 (BGE-M3) / A11 (RRF+reranker) A/B a metric to use.

Conventions:
- relevance: binary (in relevant_ids = 1, else 0). qa.jsonl annotations are
  within-category same-topic human judgments, not per-sentence graded — enough to
  measure "did the doc that should appear appear", not claiming graded relevance.
- nDCG@k = DCG/IDCG, DCG discounted by log2(rank+1); recall@k = relevant hits / all relevant.
- A/B: which=v1 goes through rag.retrieve, which=v2 goes through retrieve_v2
  (registry embedding). Both source forms are identical (data/...#id), doc id matched
  via split('#')[-1]. v1 retrieve hard-filters by category, v2 retrieve_v2 soft-boosts
  by category — each measured as-is at its "deployment state", not force-aligned.

Honest boundary: the annotation set is small (12 entries), relevance is same-topic
binary; this is a framework + baseline, not a production-grade evaluation.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

log = logging.getLogger("eval.v2.ndcg")

_REPORT_JSON = ROOT / "reports" / "v2_ndcg.json"
_REPORT_MD = ROOT / "reports" / "v2_ndcg.md"


def _qa_path() -> pathlib.Path:
    return pathlib.Path(os.getenv("RAG_QA_PATH") or (ROOT / "data" / "v2" / "rag_qa" / "qa.jsonl"))


def load_qa(path: str | pathlib.Path | None = None) -> list[dict]:
    p = pathlib.Path(path or _qa_path())
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _doc_id(source: str) -> str:
    """source='data/faq/Repair.jsonl#faq-repair-001' -> 'faq-repair-001'."""
    return str(source).split("#")[-1]


def dcg(rels: list[int]) -> float:
    """rels: relevance (0/1) in rank order. rank i (0-indexed) discounted by log2(i+2)."""
    return sum(r / math.log2(i + 2) for i, r in enumerate(rels))


def ndcg_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    rels = [1 if rid in relevant_ids else 0 for rid in ranked_ids[:k]]
    dcg_val = dcg(rels)
    n_ideal = min(len(relevant_ids), k)
    idcg = dcg([1] * n_ideal)
    return round(dcg_val / idcg, 4) if idcg > 0 else 0.0


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hit = sum(1 for rid in ranked_ids[:k] if rid in relevant_ids)
    return round(hit / len(relevant_ids), 4)


def make_retrieve_fn(which: str = "v1"):
    """Returns (query, category, k) -> [doc_id, ...]. v1=rag.retrieve, v2=retrieve_v2."""
    if which == "v2":
        from src.v2.rag.retrieve import retrieve_v2

        def fn(q, cat, k):
            return [_doc_id(d["source"]) for d in retrieve_v2(q, cat, k)]
        return fn
    from src import rag

    def fn(q, cat, k):
        return [_doc_id(d["source"]) for d in rag.retrieve(q, cat, k)]
    return fn


def evaluate(qa: list[dict], retrieve_fn, top_k: int = 5) -> dict:
    per = []
    for q in qa:
        ranked = retrieve_fn(q["query"], q.get("category", ""), top_k)
        rel = set(q["relevant_ids"])
        per.append({
            "id": q["id"], "lang": q["lang"], "category": q.get("category"),
            "ndcg@k": ndcg_at_k(ranked, rel, top_k),
            "recall@k": recall_at_k(ranked, rel, top_k),
            "ranked": ranked,
        })
    n = len(per) or 1
    by_lang: dict[str, list[dict]] = {}
    for p in per:
        by_lang.setdefault(p["lang"], []).append(p)
    return {
        "top_k": top_k, "n": len(per),
        "ndcg": round(sum(p["ndcg@k"] for p in per) / n, 4),
        "recall": round(sum(p["recall@k"] for p in per) / n, 4),
        "by_lang": {l: {"n": len(v),
                        "ndcg": round(sum(x["ndcg@k"] for x in v) / len(v), 4),
                        "recall": round(sum(x["recall@k"] for x in v) / len(v), 4)}
                    for l, v in by_lang.items()},
        "per_query": per,
    }


def _markdown(report: dict) -> str:
    L = [
        "# A10 nDCG / 召回 报告",
        "",
        f"- 检索:`{report['which']}` | top_k={report['top_k']} | 查询数 {report['n']}",
        f"- **nDCG@{report['top_k']} = {report['ndcg']}** | **recall@{report['top_k']} = {report['recall']}**",
        "",
        "> 纯标注+排序,不依赖 LLM judge/key。baseline 量化 v1 多语召回差(英日跨语、ko→ja 难),",
        "> 给 A1(BGE-M3)/A11(RRF+reranker)的 A/B 提供度量。",
        "",
        "| lang | n | nDCG | recall |",
        "|---|---|---|---|",
    ]
    for l, v in sorted(report["by_lang"].items()):
        L.append(f"| {l} | {v['n']} | {v['ndcg']} | {v['recall']} |")
    L += ["", "| id | lang | nDCG | recall | 命中排序 |", "|---|---|---|---|---|"]
    for p in report["per_query"]:
        L.append(f"| {p['id']} | {p['lang']} | {p['ndcg@k']} | {p['recall@k']} | {' '.join(p['ranked'][:5])} |")
    return "\n".join(L) + "\n"


def run(which: str = "v1", top_k: int | None = None,
        out_json: pathlib.Path | str | None = None, **_kw) -> dict:
    """nDCG main entry (serves tracks.run_selected + CLI)."""
    from src.v2 import config
    config.reload()
    top_k = top_k if top_k is not None else int(os.getenv("RAG_TOP_K", "5"))
    qa = load_qa()
    rep = evaluate(qa, make_retrieve_fn(which), top_k)
    rep["which"] = which

    jpath = pathlib.Path(out_json) if out_json else _REPORT_JSON
    jpath.parent.mkdir(parents=True, exist_ok=True)
    jpath.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    _REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    _REPORT_MD.write_text(_markdown(rep), encoding="utf-8")

    log.info("nDCG@%s=%s recall@%s=%s which=%s by_lang=%s 报告:%s",
             top_k, rep["ndcg"], top_k, rep["recall"], which, rep["by_lang"], jpath)
    return rep


def main(argv=None):
    p = argparse.ArgumentParser(description="A10 nDCG/召回 RAG 评测")
    p.add_argument("--which", default="v1", choices=["v1", "v2"], help="v1=rag.retrieve;v2=retrieve_v2")
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--out", default=str(_REPORT_JSON))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    rep = run(which=args.which, top_k=args.top_k, out_json=args.out)
    print(json.dumps({"which": rep["which"], "ndcg": rep["ndcg"], "recall": rep["recall"],
                      "by_lang": rep["by_lang"]}, ensure_ascii=False, indent=2))
    return rep


if __name__ == "__main__":
    main()
