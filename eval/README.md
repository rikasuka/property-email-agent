# eval/ — eval-driven development

This directory is the project's evaluator: it feeds the test emails through the
LangGraph graph, computes quantitative metrics, and renders a markdown report plus a
JSONL detail file. It is the support layer for "the demo doesn't blow up" and "the
numbers exist."

Design rationale (what is measured, why these thresholds, honest boundaries):
[docs/EVALUATION.md](../docs/EVALUATION.md).

## Quick start

```bash
# 0) evaluation-only dependencies (on top of the main requirements)
pip install -r eval/requirements-eval.txt

# 1) full evaluation (incl. RAGAS triad; needs OPENAI_API_KEY)
python -m eval.run

# 2) offline smoke — no key, RAGAS skipped, classification/language/risk only
FORCE_DETERMINISTIC=1 python -m eval.run --no-ragas

# 3) first 5 samples only (pre-demo smoke)
python -m eval.run --limit 5

# 4) custom paths
python -m eval.run --data data/test/emails.jsonl --out reports/eval.md
```

Outputs:

- `eval_report.md` — markdown report with thresholds inline (paste-ready)
- `eval_details.jsonl` — one line per email (truth / prediction / draft / RAG context)

Exit code: risk Recall (High) below the 0.90 hard line, or injection Recall below
1.00, or any crashed sample → returns 1 (CI gates on this; see
`.github/workflows/ci.yml`).

## What is measured

| Dimension | Metric | Tool | Threshold | Level |
|---|---|---|---|---|
| Classification | accuracy + confusion matrix + per-class P/R/F1 | sklearn | 0.80 | PASS |
| Language detection | accuracy | sklearn | 0.95 | PASS |
| Risk | precision / recall / F1 (High = positive) | sklearn | recall 0.90 | **BLOCK** |
| RAG triad | faithfulness / answer_relevancy / context_precision | RAGAS (LLM-as-judge) | 0.85 / 0.75 / 0.70 | PASS/WARN |

The rationale for every threshold lives in the `NOTES` dict in `eval/metrics.py` and
is printed verbatim into the report. The hard constraint: **risk Recall is a BLOCK
line** — a missed High means a released high-risk reply (compensation promise /
termination notice), whose cost in a property/legal context far exceeds a false alarm.

## Directory layout

```
eval/
├── run.py                 # entry (python -m eval.run): read data → run graph → score → report
├── dataset.py             # reads data/test/emails.jsonl through the TestEmail schema
├── runner.py              # runs build_graph() per sample with exception tolerance
├── state.py               # eval ↔ graph state contract (reads raw node channels)
├── metrics.py             # sklearn metrics + NOTES threshold rationale
├── ragas_eval.py          # RAG triad (RAGAS 0.2 API, LLM-as-judge)
├── report.py              # markdown rendering
├── requirements-eval.txt  # pinned evaluation-only dependencies
└── v2/                    # v2 tracks: ndcg / rag_ab / passk / injection_bench / ci_gates
```

## The evaluator ↔ graph contract

The evaluator calls `src/workflow.py`'s **`build_graph()`** (evaluation entry):

- no checkpointer; `human_approval` swapped for `node_auto_approve` (auto-release);
- `node_auto_approve` writes only `human_decision` + `final_reply` (both declared
  AgentState channels). **No flattening** — LangGraph persists only declared channels
  and silently drops extra keys; the getters read each node's raw channel
  (`language` / `classification` / `risk` are dicts, `rag_context` is list[dict]),
  with tolerance for historical str shapes;
- a single `graph.invoke({"email_text": ...})` runs to END.

The real HITL path (`build_graph_hitl` + interrupt/Command(resume)) belongs to the
Streamlit UI; evaluation never involves a live human. (Evaluating real Edit/Reject
requires manual UI operation and is outside this evaluator's scope.)

## Project bugs the evaluator exposed (fixed)

The report-not-crash design surfaced two project-body bugs as ERROR records instead of
batch crashes:

1. `src/cached_responses.py`: CJK quotation marks breaking a Python string literal
   (SyntaxError — the deterministic provider crashed on import).
2. `src/db.py save_run_log` assumed field shapes; added `_lang_field` /
   `_category_field` / `_risk_level_field` / `_confidence_field` helpers tolerant of
   both dict and str.

## Backlog (evaluation side)

1. **Extend the test set to ~30 emails** — ≥4 per class, covering ja/zh/en/ko plus
   boundary cases (`low_confidence` / `high_risk` / `mixed_lang` / sparse retrieval),
   each with full `expected_*` ground truth.
2. **Produce a real-LLM baseline routinely** — unset `FORCE_DETERMINISTIC`, configure
   a key, run `python -m eval.run`, and publish the numbers (the deterministic path is
   the floor).
3. **Run the RAGAS triad** — `--no-ragas` is only a smoke.
4. **Close the loop** — accuracy below 0.80 → read the confusion matrix → add few-shot
   examples for the confused pair → re-run. Eval-driven iteration.
