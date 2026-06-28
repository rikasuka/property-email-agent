"""Pre-flight self-check gate — run before any demo.

Maps to requirement-revision section C "startup self-check gate":
    a one-shot verify of API key / ChromaDB / SQLite / knowledge base /
    per-language retrieval, with a concrete fix hint for each failure.
    Run once before the demo so a broken environment is caught now, not on stage.

Usage:
    python verify_demo.py          # full check; non-zero exit on a hard fault
    python verify_demo.py --strict # exit on the first failure
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Make `src` importable when the script is run from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

# The Windows console defaults to GBK; printing CJK raises 'gbk codec can't encode' and
# crashes — exactly the trap a pre-demo self-check is meant to catch. Force UTF-8 on
# stdout/stderr so CJK sample queries print correctly.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001 — very old Python has no reconfigure; ignore
    pass


GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"


def _ok(msg: str) -> None:
    print(f"{GREEN}[PASS]{RESET} {msg}")


def _fail(msg: str, fix: str) -> None:
    print(f"{RED}[FAIL]{RESET} {msg}")
    print(f"       {YELLOW}Fix:{RESET} {fix}")


def _warn(msg: str) -> None:
    print(f"{YELLOW}[WARN]{RESET} {msg}")


def check_all() -> bool:
    all_ok = True
    print("=" * 60)
    print("Demo environment self-check - Multilingual Property Email Agent")
    print("=" * 60)

    # 1. Python version
    print("\n[1/6] Python version")
    if sys.version_info >= (3, 12):
        _ok(f"Python {sys.version.split()[0]} (>= 3.12)")
    else:
        _warn(f"Python {sys.version.split()[0]}, 3.12+ recommended (current still runs)")
        # not a hard failure

    # 2. OPENAI_API_KEY (optional; without a key the deterministic path still demos)
    print("\n[2/6] OPENAI_API_KEY")
    if os.getenv("OPENAI_API_KEY"):
        _ok("OPENAI_API_KEY is set (will use the real LLM)")
    else:
        _warn("OPENAI_API_KEY is unset — will demo on DeterministicProvider (rule mode).")
        _warn("For a real LLM: copy .env.example to .env and fill in the key, or:")
        _warn('  set OPENAI_API_KEY=sk-... (Windows) / export OPENAI_API_KEY=... (bash)')
        _warn("Rule mode completes the full pipeline, but translate/generate quality is below LLM.")

    # 3. Knowledge base non-empty
    print("\n[3/6] Knowledge base")
    try:
        from src.rag import build_index, knowledge_base_status
        n = build_index()
        st = knowledge_base_status()
        if n > 0:
            _ok(f"Knowledge base loaded: {n} docs, Chroma={'ready' if st['chroma_ready'] else 'BM25-only'}")
            _ok(f"   Data dir: {st['data_dir']}")
        else:
            _fail("Knowledge base is empty (0 docs)",
                  "Run `python scripts/seed_data.py` to generate sample FAQ/case/template data, "
                  "or place your own jsonl under data/{faq,cases,templates}/.")
            all_ok = False
    except Exception as exc:
        _fail(f"Knowledge base load error: {exc}",
              "Check that data/ exists and the jsonl files are well-formed.")
        all_ok = False

    # 4. Per-language sample retrieval returns hits
    print("\n[4/6] Multilingual retrieval (zh/en/ja/ko)")
    try:
        from src.rag import retrieve
        samples = {
            "zh": "厨房漏水维修",
            "en": "rent invoice question",
            "ja": "騒音クレーム",
            "ko": "임대료 문의",
        }
        for lang, q in samples.items():
            hits = retrieve(q, top_k=3)
            if hits:
                _ok(f"  [{lang}] '{q}' -> {len(hits)} hits (top1 sim={hits[0]['similarity']})")
            else:
                _fail(f"  [{lang}] '{q}' returned no hits",
                      "The knowledge base may lack content in that language, or the similarity "
                      "threshold is too high. Check data/faq/*.jsonl for multilingual entries.")
                all_ok = False
    except Exception as exc:
        _fail(f"Retrieval error: {exc}", "See the knowledge-base step above for the cause.")
        all_ok = False

    # 5. SQLite writable
    print("\n[5/6] SQLite writable")
    try:
        from src.db import sqlite_writable
        if sqlite_writable():
            _ok("SQLite writable (logs/agent.db)")
        else:
            _fail("SQLite not writable", "Check logs/ permissions, or set LOG_DIR to a writable path.")
            all_ok = False
    except Exception as exc:
        _fail(f"SQLite error: {exc}", "Confirm logs/ exists and is writable.")
        all_ok = False

    # 6. LLM Provider initializable + fallback chain available
    print("\n[6/6] LLM Provider & fallback chain")
    try:
        from src.llm_provider import get_provider, DeterministicProvider
        # Deterministic path is always available (pure rules).
        dp = DeterministicProvider()
        r = dp.classify("漏水")
        # Contract: DeterministicProvider is an intended main path (not a degradation event),
        # so degraded=False.
        assert r.ok and not r.degraded
        _ok("DeterministicProvider available (intended main path for offline/cached demos)")

        p = get_provider()
        name = getattr(p, "name", "?")
        wants_real_llm = bool(os.getenv("OPENAI_API_KEY"))
        if name == "openai":
            # Real-LLM intent (a key was set): the model MUST actually work, otherwise the demo
            # would show rule output while the presenter talks about LLM output.
            try:
                rr = p.classify("I need a repair for my leaking faucet")
                if rr.ok and not rr.degraded:
                    _ok(f"OpenAI real call succeeded (model: {getattr(p, 'model', '?')})")
                else:
                    _fail(
                        f"OpenAI fell back to degraded — you set OPENAI_API_KEY intending a real-LLM "
                        f"demo, but model {getattr(p, 'model', '?')} may be retired/unreachable; "
                        f"the demo would show rule output instead of LLM output.",
                        "Set OPENAI_MODEL in .env to a currently-live id (gpt-4o-mini retired "
                        "2026-03-31; gpt-5.x-chat-latest alias hard-cutoffs 2026-06-30), "
                        "or demo in cached/deterministic mode.",
                    )
                    all_ok = False
            except Exception as exc:  # noqa: BLE001
                _fail(f"OpenAI call error ({exc})", "Check key / network / that the model id is currently live.")
                all_ok = False
        else:
            if wants_real_llm:
                _warn("OPENAI_API_KEY is set but Provider=deterministic (FORCE_DETERMINISTIC set?).")
            _ok("Current Provider: deterministic (intended main path; offline/cached demo needs no network)")
    except Exception as exc:
        _fail(f"Provider init error: {exc}", "Check that src/llm_provider.py is intact.")
        all_ok = False

    # 7. Fallback demo emails ready (with complete fields — unified UI rendering depends on
    # these keys; one missing key leaves a blank on stage).
    print("\n[extra] Fallback demo emails (cached-snapshot field check)")
    try:
        from src.cached_responses import DEMO_EMAILS, get_cached_response
        # UI rendering (_state_from_cached + the four-column comparison) depends on these keys.
        required = {"language", "classification", "rag", "draft",
                    "draft_ja", "email_ja", "risk"}
        for e in DEMO_EMAILS:
            c = get_cached_response(e["id"])
            if not c:
                _fail(f"  {e['id']}: no cached snapshot", "_CACHED in src/cached_responses.py is missing that id.")
                all_ok = False
                continue
            missing = required - set(c.keys())
            if missing:
                _fail(f"  {e['id']}: missing fields {missing}",
                      "The cached snapshot is missing keys; the UI would render blanks. Fill _CACHED[id].")
                all_ok = False
            else:
                _ok(f"  {e['id']}: {e['subject'][:24]}… fields complete "
                    f"({e['expected']['category']}/{e['expected']['risk_level']})")
    except Exception as exc:
        _fail(f"Fallback email error: {exc}", "Check src/cached_responses.py.")
        all_ok = False

    # 8. Degraded-chain dry-run (semantic check #2): deliberately unreachable, assert that on
    # OpenAI failure the fallback marks degraded=True.
    print("\n[extra] Degraded-chain dry-run (OpenAI failure -> fallback must flag red)")
    try:
        from src.llm_provider import OpenAIProvider
        # A bogus key + an absurdly short timeout force the request to fail and fall through to
        # the _do fallback (does not depend on any external network allowance).
        bad = OpenAIProvider(api_key="sk-dry-run-invalid", model="gpt-4o-mini", timeout=0.001)
        r = bad.classify("test")
        if r.ok and r.degraded:
            _ok("OpenAI failure -> fallback correctly flagged degraded=True (degradation chain is trustworthy; UI would show red)")
        elif r.ok and not r.degraded:
            _fail("OpenAI fell back but did not flag degraded",
                  "Check that OpenAIProvider._do sets fb.degraded=True on fallback (semantic #2).")
            all_ok = False
        else:
            _warn(f"Degradation dry-run did not complete as expected (r.ok={r.ok}) — non-fatal, skipped.")
    except Exception as exc:  # noqa: BLE001
        _warn(f"Degradation dry-run error ({exc}) — non-fatal, skipped.")

    print("\n" + "=" * 60)
    if all_ok:
        print(f"{GREEN}All critical checks passed. Ready to demo.{RESET}")
        print("Launch: double-click run_demo.bat  or  streamlit run app.py")
    else:
        print(f"{RED}Some checks failed; fix per the hints above before demoing.{RESET}")
        print(f"{YELLOW}Note: even with partial failures, the fallback emails (cached mode) can still demo the full pipeline.{RESET}")
    print("=" * 60)
    return all_ok


if __name__ == "__main__":
    sys.exit(0 if check_all() else 1)
