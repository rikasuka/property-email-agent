# property-email-agent v2 — the decoupled evolution layer

v2 is an evolution layer stacked on top of v1. **Core discipline: not one line of v1
changes** (`src/workflow.py` / `src/llm_provider.py` / `src/rag.py` / `src/db.py` /
`eval/*` / `data/test/*` are all frozen). Every v2 capability is switch-gated, and
**all switches default to off = v1 behavior**. Any v2 failure can be rolled back with
`V2_ENABLED=0`.

Design source: [docs/EVOLUTION.md](../../docs/EVOLUTION.md) (ADOPT items A1–A15).
This document is the "as-built" self-description for consistency checks against the
design.

---

## Five decoupling patterns

| Pattern | Location | Governs | Why it targets a v1 pain point |
|---|---|---|---|
| **Middleware chain (chain of responsibility)** | `middleware/` wrapping `LLMProvider` | A5 PII / A8 Spotlighting / A4 Trace / A13 routing | v1's Provider is a single choke point (every node resolves `get_provider()`), so wrapping one object covers everything: prompts, tools, and memory share one governance point. Hard chain-order invariant: **Spotlighting → PII → Trace** (Trace must be last so it never records cleartext PII). Wiring into the v1 graph happens via `engage_v2()` (rebinding `workflow.get_provider` — see below), **not** state injection: LangGraph filters state by each v1 node's `AgentState` annotation and would strip an injected `__provider__` key. |
| **Registry + strategy** | `rag/`, `guardrails/` | A1 BGE-M3 / A11 RRF + reranker / A2+A8 guardrail chain | embedding / fusion / reranker / guardrail are interfaces with coexisting v1 and heavyweight implementations, switched by env and A/B-tested side by side. **A11 discipline: defaults switch only after an A/B win.** An early fusion-only A/B was a tie (kept the simpler option at the time); the later five-config A/B including the BGE reranker crowned `rrf+bge`, which is the **shipped default** in `config.py`. |
| **Graph composition** | `graph.py` | A6 CRAG grade→HITL / A7 MCP / A9 token gate | a compiled LangGraph is immutable and out-edges can't be overridden → rebuild the topology reusing all 10 v1 nodes as atoms, adding only the grade node. Zero node-logic duplication. |
| **Eval tracks** | `eval/v2/` | A3 pass^k / A2 injection ASR / A10 nDCG / A11 A/B | each track is independent; `EVAL_TRACKS` selects, `EVAL_MODE=mock/llm` switches stub vs real. |
| **Config-driven** | `config.py` | every capability on/off + degradation | schema-driven single source of truth; turning anything off = v1. |

**Other locations:** `memory/thread_store.py` (A12), `audit/tamper_evident.py` (A14),
`provider_extensions/grammar.py` (A15), `tools/mcp_client.py` (A7),
`nodes/{grade,hitl_secure}.py` (A6/A9).

---

## How the middleware actually engages (honest correction of an earlier claim)

Adversarial verification caught a wrong assumption: injecting
`__provider__ = get_provider_v2()` into the invoke's initial state does **not** reach
v1 nodes. The five v1 LLM nodes are annotated `state: AgentState`, and `__provider__`
is declared only on `V2AgentState`; LangGraph filters state by the node's annotation
schema and **strips the key**, so `state.get("__provider__")` is always `None` inside
v1 nodes and they always fall back to their own `get_provider()` call.

That fallback is the reliable engage point. `src.v2.engage_v2()` rebinds the
`workflow` namespace's `get_provider` to a thunk returning `get_provider_v2()`
(idempotent via a `__v2_engaged__` marker, reversible via `_v2_original`):

- **zero v1 source edits** (only a runtime rebinding of the module attribute);
- all five LLM nodes covered; `get_provider_v2` uses the original
  `llm_provider.get_provider` internally (no recursion);
- `V2_ENABLED=0` → no rebinding (= v1); `eval.run` never imports `src.v2`, so the
  baseline is untouched.

**Hard proof**
(`tests/v2/test_provider_inject_passthrough.py::test_engage_v2_middleware_masks_email_for_v1_nodes`):
an email containing `tanaka@example.com`, run through the *unmodified* v1 graph after
`engage_v2()`, reaches the inner provider's `classify` as `[PII_EMAIL_1]` — proving
the middleware chain genuinely covers v1 nodes (the assertion cannot be satisfied by
the deterministic fallback, so it is not a tautology).

**Two entry points:**

- Programmatic (eval / scripts / single end-to-end run):
  `src.v2.run_email_v2(email_text, email_id, thread_id)` — `engage_v2()` + A12 memory
  recall (injected into the observable timeline) + `build_graph_v2` (auto-approve to
  END) + A12 memory capture. This is the real runtime caller of
  `recall/capture_thread_memory` (previously dead code).
- UI: `app.py::init_graph` reads `UI_GRAPH` — `v2` triggers `engage_v2()` +
  `build_graph_v2_hitl()`; default `v1`. The HITL interrupt/Command flow is unchanged.

---

## Structured-output contract

Every v1 provider method returns `LLMResult(ok, degraded, data, raw, latency_ms,
note)` where **`data` is a structured dict**, never a bare string — v1's structured
degradation contract, which v2 reuses unchanged:

| Method | `data` fields |
|---|---|
| `classify(email_text)` | `{category, confidence, matched_keywords}` |
| `detect_language(email_text)` | `{lang, confidence, scores}` |
| `generate_draft(...)` | `{draft, grounded}` |
| `risk_check(draft, email_text)` | `{level, reasons, blocker}` |
| `translate(text, lang)` | `{translation}` |

v2 nodes (including `node_grade_documents`) read these structured fields — never parse
raw text. `LLMResult.degraded=True` means "degraded but still returned a structured
fallback"; nodes record it on `timeline.degraded`.

---

## Config switches (`config.py`; defaults reproduce v1 unless noted)

| Switch | Purpose | When off |
|---|---|---|
| `V2_ENABLED` | v2 master switch | back to v1 |
| `EVAL_MODE` | mock/llm | mock (deterministic stub) |
| `EVAL_TRACKS` | which tracks to run | empty = all |
| `LANGFUSE_ENABLED` | A4 trace | no-op (= v1, no tracing) |
| `PII_MASK` | off/regex/presidio/llm | off (= v1 cleartext) |
| `SPOTLIGHTING_ENABLED` | A8 data delimiting | off |
| `PROMPT_GUARD` | off/regex/promptguard2 | off (regex-only = v1) |
| `RAG_EMBEDDING` | v1/bge_m3/api | v1 |
| `RAG_FUSION` | **rrf (shipped default, A/B winner)** / max_norm | — |
| `RAG_RERANKER` | **bge (shipped default)** / v1 / off | — |
| `GRADE_MODE` | disabled/enabled (A6) | disabled (always → generate = v1) |
| `MCP_TOOLS_ENABLED` | A7 tools | off |
| `HITL_TOKEN_CHECK` | A9 server-side token gate | off (= v1 demo) |
| `MEMORY_THREAD` | A12 cross-email memory | off (= v1 stateless) |
| `AUDIT_TAMPERPROOF` | A14 tamper-evident audit | off (= v1) |
| `MODEL_ROUTER` | A13 routing + prefix cache | off (= v1 single tier) |
| `GRAMMAR_BACKEND` | A15 grammar constraint | off (= v1) |
| `UI_GRAPH` | v1/v2 | v1 |
| `ASR_MAX` / `FPR_MAX` | A2 CI regression-net thresholds | 0.50 / 0.30 |

---

## Honest boundary list (no inflation)

- **A6 grade:** rule-based scoring (zero LLM), not true CRAG's LLM relevance grader —
  a deliberate choice for a hot-path node. (The full adaptive graph — see
  [docs/AGENTIC_RAG.md](../../docs/AGENTIC_RAG.md) — adds real LLM graders behind
  `AGENTIC_RAG=adaptive`.)
- **A8 ASR:** without Prompt-Guard-86M the guardrail degrades to regex, landing at the
  regex baseline (~0.46 ASR); actually lowering ASR is a real-LLM property.
- **A9 HITL token:** the token gate is an **additional** check on High releases; it
  does **not** replace v1's confidence gate (see below).
- **A12 memory:** recall enters the **observable timeline** but **not the draft** —
  v1's `node_generate` signature has no memory parameter and v1 is frozen; a v2
  generate node is the long-term path.
- **A13 routing / prefix cache:** routing is currently **trace-observable only**
  (taking effect requires a routing-aware provider); prefix cache is **off by
  default** — enable only after a live `cached_tokens` check.
- **A14 audit:** **tamper-EVIDENT, not tamper-PROOF** — crashes and single-point
  tampering are visible; an attacker with write access to both the DB and the chain
  defeats it (anchoring to WORM/off-site storage is the long-term fix).
- **A15 grammar:** a **stub**, off by default; real enforcement needs self-hosted
  vLLM/SGLang.

### A9 semantics correction (conf < 0.6 → High demoted to Medium; not a min-cap)

v1's actual rule (`src/llm_provider.py`):

```python
if level == "High" and conf < 0.6:   # → level = "Medium" + "needs human review"
```

This is a per-verdict confidence gate on a single risk judgment (judge stability: an
uncertain High must not auto-escalate), **not** a global confidence floor. A9's token
gate stacks orthogonally on top: any email still judged High (`blocker=True`) requires
a valid `HITL_TOKEN` to release, otherwise the server rejects.

---

## How to verify

```bash
# v2 test suite
python -m pytest tests/v2/ --import-mode=importlib -q

# v1 baseline (guards against v2 contamination; must stay EXIT=0:
# classification/language/risk 1.0, injection 4/4)
python -m eval.run

# eval tracks (mock mode)
EVAL_TRACKS=passk,injection,ndcg,rag_ab EVAL_MODE=mock python -m eval.v2.tracks

# RAG A/B (never auto-switches defaults — evidence only)
python -m eval.v2.rag_ab --top_k 5

# v2 programmatic entry, one email end to end
# (middleware engaged + A12 memory loop; PII_MASK=regex makes masking visible)
V2_ENABLED=1 PII_MASK=regex MEMORY_THREAD=1 python -c "from src.v2 import run_email_v2; \
  s=run_email_v2('件名:水漏れの修理依頼。tanaka@example.com まで連絡ください。蛇口が漏水。','demo'); \
  print('draft ok' if s.get('draft') else 'NO DRAFT', [t['step'] for t in s.get('timeline',[])])"
```

**Hard proof that v1 is untouched:** `git diff` must show zero changes to
`src/workflow.py / src/llm_provider.py / src/rag.py / src/db.py / eval/* /
data/test/emails.jsonl` (additions live only under `src/v2/ eval/v2/ data/v2/
tests/v2/`).
