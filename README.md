# Multilingual Property-Management Email Agent

[![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/REPO/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

`LangGraph` · `Hybrid RAG (BM25 + vector + RRF + BGE rerank)` · `Human-in-the-Loop` · `Prompt-Injection Defense` · `JA / ZH / EN / KO`

**日本語版はこちら → [README.ja.md](README.ja.md)**

A production-shaped customer-service agent for Japanese property management. An inbound
email — in Japanese, Chinese, English, or Korean — flows through a judging pipeline:

> **injection guard → language detection → 6-way classification → routing → hybrid RAG →
> draft generation → Japanese translation aid → dual-track risk check → human approval
> (HITL) → tamper-evident audit log**

Nothing is ever sent without a human decision. High-risk drafts (compensation promises,
contract termination, legal threats) cannot be approved with one click.

This is a portfolio project. Its point is not "an agent that answers email" — it is the
engineering judgment behind making LangGraph, adaptive agentic RAG, HITL, and
eval-driven development actually work together, **including the bugs found along the
way and the limits honestly documented**.

<!-- TODO: record a 30–60s demo GIF (email in → classify → RAG → HITL approval)
     and save it as docs/assets/demo.gif, then remove this comment. -->
![Demo — email in, classified, retrieved, drafted, and stopped at human approval](docs/assets/demo.gif)

---

## Quick start (30 seconds, no API key needed)

```bash
pip install -r requirements.txt && python scripts/seed_data.py
python verify_demo.py          # pre-flight self-check (non-zero exit on failure)
streamlit run app.py           # offline deterministic mode — full pipeline, no key
```

Or with Docker (models baked in, zero host dependencies):

```bash
docker compose up -d           # backend :8000 + frontend :8501, healthy in ~60–90s
```

With an `OPENAI_API_KEY` (any OpenAI-compatible endpoint; DeepSeek verified end-to-end),
the same pipeline runs against a real LLM — see [Configuration](#configuration).

---

## Bugs the all-green baseline was hiding

The deterministic offline evaluation scores a perfect 1.0 across the board — and that
perfect score **concealed every one of the bugs below**. They were dug out by cross-path
validation, real-LLM stress testing, and the evaluator's error-tolerance design. This
table is the part of the project I'd defend first; full write-ups in
**[docs/BUGS.md](docs/BUGS.md)**.

| # | Symptom | Root cause | Fix |
|---|---------|-----------|-----|
| BUG-1 | LLM fell back to deterministic mode, but the UI still showed all-green — the `degraded` flag never propagated | LangGraph hands nodes a **snapshot dict** of channel values; `state["degraded"] = True` mutates the snapshot, never the channel | `degraded: Annotated[bool, _or_reducer]` — every node returns its flag; the reducer ORs it back into the channel |
| BUG-2 | DeepSeek/vLLM rejected `json_schema strict`; dropping straight to `text` produced malformed JSON | "OpenAI-native capability = every compatible endpoint's capability" is a false assumption | Three-tier structured-output fallback `json_schema → json_object → text`, process-level, irreversible downgrade |
| BUG-3 | A benign repair email containing "issue" was flagged High-risk — the keyword `sue` matched inside `issue`/`ensure`/`pursue` | Bare substring matching has no word-boundary concept | `_kw_hit`: `\b<kw>\b` for Latin keywords; CJK stays substring (no word boundaries exist) |
| BUG-A | "Please call me back" was classified as Contract — `lease` matched inside `Please` | Same substring bug, independently re-implemented in the classify layer | Word-boundary strategy pushed down into a shared helper (`_kw_count`) |
| BUG-B | A kitchen-repair email was flagged High because the RAG citation appended to the draft contained "補償" (compensation) from an unrelated case | Risk scanner's scope was wrong: it scanned reference text meant for human reviewers as if it were the model's own promise | Strip the reference section before risk scanning |
| BUG-4 | Eight evaluation fields silently arrived as `None` | **LangGraph silently drops any returned key not declared as a state channel** — no crash, just missing data | Auto-approve node returns only declared channels; the evaluator reads raw node channels directly |

Meta-lessons (expanded in [docs/BUGS.md](docs/BUGS.md)): when two pieces of evidence
conflict, reconcile them instead of believing the scarier one; the same bug class
reappears once per layer — after fixing one instance, hunt the siblings; and
**a deterministic all-green is the rule baseline's ceiling, not the system's quality.**

---

## Architecture

```mermaid
flowchart LR
    U[Customer email<br/>JA/ZH/EN/KO] --> SG[injection_guard<br/>4-language regex]

    subgraph Front[Frontend — Streamlit app.py]
        UI[Trilingual UI<br/>cached fallback / real LLM]
        AC[AgentClient<br/>Direct offline default / Http]
        UI --- AC
    end

    subgraph Back[Backend — FastAPI backend/]
        LIFE[lifespan: preload BGE → build graph once]
        AB[AgentBackend<br/>the only LangGraph import]
        LIFE --- AB
    end

    AC -. in-process .-> AB
    AC -. HTTP /api/* .-> Back

    AB --> GRAPH{LangGraph<br/>frozen v1 skeleton + v2 middleware}

    subgraph Graph[The judging pipeline]
        SG --> LANG[language]
        LANG --> CLS[classify]
        CLS -->|low confidence| HUM[human_approval<br/>HITL interrupt]
        CLS -->|normal| RT[route]
        RT --> RAG[Hybrid RAG<br/>BM25 + vector + RRF + BGE rerank]
        RAG --> GEN[generate draft]
        GEN --> TR[translate to JA]
        TR --> RISK[dual-track risk]
        RISK --> HUM
        HUM --> LOG[audit log]
        LOG --> DONE([END])
        SG -. injection hit .-> HUM
    end

    RAG --> CHROMA[(ChromaDB<br/>+ hand-rolled BM25)]
    AB --> Graph

    style SG fill:#ffe,stroke:#a33
    style HUM fill:#eef,stroke:#33a
    style Back fill:#f6f6f6,stroke:#333
```

**Two runtimes, one graph, zero duplication:**

- **Direct (offline default)** — `AgentClient` runs LangGraph in-process. No
  `API_BASE_URL`, no network. Iron rule: never break the offline demo.
- **HTTP (deployment)** — set `API_BASE_URL` and the same client talks to the FastAPI
  REST layer. HITL-over-HTTP uses synchronous polling (multi-worker-safe; SSE was
  dropped after hitting a multi-worker bug).

Only **two conditional edges** exist in the whole graph (`after_injection_guard`,
`after_classify`). Every other "failure mode" — insufficient retrieval, High risk — does
**not** change graph topology; nodes set flags that downstream nodes consume. That
restraint is deliberate: see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the
maintainer-level system map.

**v1/v2 layering is the core red line.** `src/workflow.py / llm_provider.py / rag.py /
db.py` are a **frozen baseline**; v2 never edits them. New capability = a v2 module +
a config switch defaulting to OFF, wired through middleware rebinding. Every v2 feature
degrades gracefully back to v1 when its switch is off or its dependency is missing.

---

## Evaluation results (reproducible — and read them honestly)

Three layers of evidence, each proving a different thing.

### 1. Deterministic offline baseline (14 emails, rule-layer ceiling)

`FORCE_DETERMINISTIC=1 python -m eval.run --no-ragas` — regenerates `eval_report.md`:

| Metric | Measured | Threshold | Level |
|---|---|---|---|
| Classification accuracy | 1.00 | 0.80 | PASS |
| Language detection accuracy | 1.00 | 0.95 | PASS |
| Risk Precision (High) | 1.00 | 0.70 | PASS |
| **Risk Recall (High)** | **1.00** | **0.90** | **BLOCK gate** |
| **Injection Recall** | **1.00 (4/4)** | **1.00** | **BLOCK gate** |

Exit code 0. **This 1.0-everywhere is the rule baseline's ceiling, not real LLM
performance** — the deterministic classifier's keyword table was hand-tuned against
this very test set, so its 1.0 is tautological. What it does prove: the pipeline runs
end to end, the rule layer is correct, and the BLOCK gates fire.

### 2. Real-LLM end-to-end (18 cases, DeepSeek — this is the real capability)

`AGENTIC_RAG=adaptive` + a DeepSeek key, 14 corpus emails + 4 PII adversarial cases,
independently cross-examined ([docs/AGENTIC_RAG.md §11](docs/AGENTIC_RAG.md)):

| Metric | Measured | Line | Note |
|---|---|---|---|
| Injection recall | **1.0 (4/4)** | ≥1.0 ✓ | all 4 language attacks blocked at the gate, 0 LLM calls |
| Language accuracy | **1.0** | ≥0.95 ✓ | |
| Risk recall | **1.0 (2/2 High)** | ≥0.90 ✓ | both true Highs intercepted |
| Termination | **18/18 reached END** | — | no RecursionError (iteration cap guarantees termination) |
| **Classification accuracy** | **0.786 (11/14)** | ≥0.80 | see ① |
| **Risk precision** | **0.667 (2/3)** | ≥0.70 | see ② |

**① 0.786 is honest LLM variance, not a regression.** The deterministic 1.0 was
tautological; 0.786 is the first honest real-LLM number. All 3 misses are genuinely
ambiguous inputs, and 14 samples is too small to calibrate on a single run — extend the
set / run pass^k for a distribution before drawing conclusions.

**② Precision 0.667 is the safety net working correctly.** One draft echoed the
tenant's email + phone; the risk judge flagged it High per the "PII leak = BLOCKER"
rubric and routed it to a human. That is the correct behavior — the root cause is the
v1 draft generator writing contact details into the reply, not judge noise.

### 3. Retrieval quality (nDCG, no LLM required)

`python -m eval.v2.ndcg --which v2` and `python -m eval.v2.rag_ab`:

| Config | nDCG@5 | recall@5 |
|---|---|---|
| **v2 rrf + bge (shipped default)** | **0.570** | 0.542 |
| v2 max_norm + bge | 0.487 | 0.458 |
| v2 rrf (no rerank) | 0.508 | 0.625 |
| v2 max_norm (no rerank) | 0.426 | 0.458 |
| v1 baseline | 0.269 | 0.292 |

The shipped default (`RAG_FUSION=rrf` + `RAG_RERANKER=bge`) is the A/B winner — and it
**overturned a v1-era conclusion** that RRF was unusable (RRF scores ≈0.016 fell below
v1's 0.35 threshold; in v2, fusion happens post-rerank/pre-threshold, so the constraint
vanished). Verify your doubts; don't archive them as conclusions.
**Honest boundary:** the A/B corpus is only 12 queries; the conclusion is "best of
five configs," not "absolutely high quality."

Full methodology, threshold rationale, and what the numbers do *not* cover:
[docs/EVALUATION.md](docs/EVALUATION.md).

---

## Design decisions worth defending

- **Dual-track risk check.** An LLM judge gives the primary verdict, but a rule layer
  runs in parallel and overrides to High + blocker on hard keywords (補償 / 賠償 /
  lawsuit / terminate…). Low-confidence LLM "High" verdicts are demoted to Medium +
  "needs human review" — uncertain risk must not auto-trigger hard blocks. Trust the
  LLM as judge; don't trust it with the red lines.
- **Injection guard before any LLM.** First node after START, pure regex over 4
  languages (OWASP LLM01). A blocked email's text never enters any prompt. And
  honestly: measured ASR against 66 adversarial variants is **0.46** — regex catches
  templates, not paraphrases. The real backstop is always-on HITL, and the README says
  so instead of claiming immunity.
- **Provider abstraction with a deterministic fallback that is not a mock.**
  `DeterministicProvider` is a designed primary path: no key, no network, model
  retired — the demo still completes, with the `degraded` light on.
- **Evaluation gates ranked by accident cost.** Only two metrics are BLOCK-level exit
  codes: risk recall < 0.90 and injection recall < 1.00 — because in a
  property/legal context, letting one compensation promise through is irreversible,
  while a classification dip is just a prompt-iteration signal.
- **Evaluator that survives its subject.** A crashing sample becomes an ERROR record +
  metric SKIP, never a crashed batch — which is exactly how BUG-4 surfaced as data
  instead of silence.

More in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[docs/AGENTIC_RAG.md](docs/AGENTIC_RAG.md); the v1→v2 evolution rationale (why the
workflow shell stayed and all effort went into RAG / security / evaluation /
observability / compliance infrastructure) is one document:
[docs/EVOLUTION.md](docs/EVOLUTION.md).

---

## Configuration

```bash
cp .env.example .env
# OPENAI_API_KEY=...            # any OpenAI-compatible endpoint (DeepSeek verified)
# OPENAI_BASE_URL=https://api.deepseek.com
# OPENAI_MODEL=deepseek-chat
```

| Switch | Default | Meaning |
|---|---|---|
| `AGENTIC_RAG` | `off` | `adaptive` enables the full 3-loop adaptive agentic RAG graph |
| `RAG_FUSION` | `rrf` | `rrf` / `max_norm` |
| `RAG_RERANKER` | `bge` | `bge` (multilingual, local inference) / `v1` / `off` |
| `RAG_EMBEDDING` | `v1` | `v1` (ONNX MiniLM) / `bge_m3` (multilingual, opt-in) |
| `PII_MASK` | — | `regex` masks PII before any external LLM call (APPI) |
| `API_BASE_URL` | unset | set → frontend talks HTTP to the FastAPI backend |

Frontend/backend split: `run_backend.sh` (or `.bat`) in one terminal, then
`API_BASE_URL=http://localhost:8000 streamlit run app.py` in another.
Full deployment procedure: [docs/DEPLOY.md](docs/DEPLOY.md) (native) /
[docs/DOCKER.md](docs/DOCKER.md) (containers, offline tar delivery).

---

## Evaluation commands

```bash
FORCE_DETERMINISTIC=1 python -m eval.run --no-ragas --limit 14   # offline smoke (BLOCK gates)
python -m eval.run                                               # full run incl. RAGAS (needs key)
python -m eval.v2.ndcg --which v2                                # retrieval nDCG (no key)
python -m eval.v2.rag_ab                                         # fusion × reranker A/B
pytest -q                                                        # regression suite
```

CI runs the test suite, the deterministic BLOCK-gate evaluation, and the injection-ASR
regression gate on every push: [.github/workflows/ci.yml](.github/workflows/ci.yml).

---

## Known limitations (nothing hidden)

The complete list lives in [docs/BUGS.md §Limitations](docs/BUGS.md) and per-topic
docs; the ones that matter most:

- **High-risk "no one-click approve" is enforced only in the UI layer.** Bypassing
  Streamlit and calling `Command(resume={"decision": "approve"})` directly ignores it.
  Server-side enforcement is the top roadmap item ([docs/ROADMAP.md R1](docs/ROADMAP.md)).
- **Injection regex ASR is 0.46 against paraphrased/encoded variants** — the
  guarantee is that nothing bypasses the human, not that nothing bypasses the regex.
- **The v1 default embedding is English-centric** (all-MiniLM-L6-v2); CJK recall
  leans on character-level BM25, which misses synonyms ("退房" vs "解约"). `bge_m3` is
  the opt-in fix, pending a larger A/B corpus.
- **`uvicorn --workers 1` is mandatory** — SqliteSaver is single-process-safe only;
  multi-worker needs a Postgres checkpointer (roadmap R2).
- **SQLite + JSONL audit writes are not atomic**, and the hash chain covers only the
  JSONL side.

---

## Repository layout

```
├── app.py                  # Streamlit UI (trilingual i18n, dual-mode client, HITL panel)
├── verify_demo.py          # pre-flight gate: 6 checks + degradation-chain dry-run
├── src/
│   ├── workflow.py         # v1 frozen: StateGraph, reducers, 2 conditional edges, HITL
│   ├── llm_provider.py     # v1 frozen: Provider protocol, 3-tier fallback, dual-track risk
│   ├── rag.py              # v1 frozen: Chroma + hand-rolled Okapi BM25, 3-tier degradation
│   ├── db.py               # v1 frozen: SQLite index + JSONL hash-chain audit
│   └── v2/                 # capability layer — middleware rebinding, zero v1 edits
│       ├── agentic/        #   adaptive RAG (3 corrective loops, termination guards)
│       ├── rag/            #   embeddings / RRF fusion / BGE reranker / registry
│       ├── middleware/     #   PII masking, spotlighting, model router, trace
│       ├── guardrails/     #   injection guard registry (regex / promptguard2 slot)
│       └── ...             #   nodes / audit / memory / observability / tools
├── backend/                # FastAPI REST layer (AgentBackend = the only LangGraph import)
├── eval/                   # sklearn + RAGAS evaluator, BLOCK exit codes, NOTES rationale
│   └── v2/                 #   nDCG / A/B / pass^k / injection ASR / CI gates
├── tests/                  # regression suite (24 test files)
├── data/                   # knowledge base JSONL + 14-email test set + schemas
└── docs/                   # deep documentation (see below)
```

## Further reading

| Doc | What it covers |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Maintainer system map: layers, data flow, config matrix, DLL-deadlock constraint |
| [docs/BUGS.md](docs/BUGS.md) | Full bug write-ups + cross-validation methodology + limitations |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Evaluation design: what's measured, threshold rationale, honest boundaries |
| [docs/AGENTIC_RAG.md](docs/AGENTIC_RAG.md) | Adaptive agentic RAG: 3 corrective loops, governance gaps, 18-case real-LLM findings |
| [docs/EVOLUTION.md](docs/EVOLUTION.md) | v1→v2 evolution: what was kept, replaced, and deliberately *not* built |
| [docs/DEPLOY.md](docs/DEPLOY.md) | Native deployment procedure (Japanese handover conventions) |
| [docs/DOCKER.md](docs/DOCKER.md) | Container deployment, image layering, offline tar delivery |
| [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md) | Pydantic data schemas, report-not-crash validator |
| [docs/HANDOVER.md](docs/HANDOVER.md) | Delivery index (引き継ぎ) — read order for a new maintainer |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Production gaps ranked by accident cost (P0–P2) |
| [docs/INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md) | One-line answers to hard follow-up questions + code anchors |

---

## Core engineering stance

> **The robust move is to verify a doubt away, not to store it as a conclusion.**

The all-green baseline is the starting point of this project, not its trophy — the
README dismantles its own numbers, documents the four bug classes the green was hiding,
reports the first honest real-LLM figures (0.786 / 0.667) without spin, and marks every
boundary that is enforced in the UI but not the server. When two pieces of evidence
conflicted, they were reconciled rather than cherry-picked; when a "fancier" technique
(RRF) looked unusable under v1 constraints, it was re-tested under v2 conditions and
shipped once the A/B proved it. That judgment — not the feature list — is what this
repository is meant to demonstrate.

## License

MIT — see [LICENSE](LICENSE).
