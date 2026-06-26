"""SQLite audit log + JSONL decision timeline.

Maps to requirements spec section 5.10 + revision notes 5.10 "structured JSONL + audit hash chain (bonus)":
  - SQLite table agent_runs: one row per email, with key fields.
  - JSONL phase_journal.jsonl: one row per node, with step/in/out/latency/timestamp.
  - Audit hash chain: each log record carries the SHA-256 of the previous record,
    forming a tamper-evident chain (bonus for property/legal compliance).

Terminology clarification (audit != trace, don't conflate them):
  - This module is an [audit log] -- immutable decision provenance (who, when, on
    which email, made what decision); the hash chain provides tamper-evidence.
    Aimed at compliance/legal, not debugging.
  - [Distributed tracing] (Langfuse/LangSmith/OTel) is a separate concern: it
    records the prompt/response/token/latency of each LLM call, aimed at debugging
    and cost analysis. This MVP enables only audit by default; tracing is
    optionally enabled via env vars such as LANGSMITH_TRACING (see .env.example).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

LOG_DIR = Path(os.getenv("LOG_DIR", Path(__file__).resolve().parent.parent / "logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)
SQLITE_PATH = LOG_DIR / "agent.db"
JSONL_PATH = LOG_DIR / "phase_journal.jsonl"

_LAST_HASH = "GENESIS"


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(SQLITE_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS agent_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email_id TEXT,
            email_text TEXT,
            language TEXT,
            category TEXT,
            confidence REAL,
            risk_level TEXT,
            human_decision TEXT,
            final_reply TEXT,
            degraded INTEGER,
            timeline_json TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    return conn


def _load_last_hash() -> str:
    global _LAST_HASH
    if JSONL_PATH.exists() and JSONL_PATH.stat().st_size > 0:
        last_line = ""
        for last_line in JSONL_PATH.read_text(encoding="utf-8").splitlines():
            if last_line.strip():
                pass
        try:
            _LAST_HASH = json.loads(last_line).get("hash", "GENESIS")
        except Exception:  # noqa: BLE001
            _LAST_HASH = "GENESIS"
    return _LAST_HASH


_load_last_hash()


def _append_jsonl(record: dict) -> str:
    """Write one JSONL record and return its hash (for the next record to link to). Implements the audit hash chain."""
    global _LAST_HASH
    record["prev_hash"] = _LAST_HASH
    canon = json.dumps(record, sort_keys=True, ensure_ascii=False)
    h = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    record["hash"] = h
    with JSONL_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    _LAST_HASH = h
    return h


def _lang_field(state: dict[str, Any]) -> str:
    """language may be a dict ({"language":"ja"}) or an already-flattened str ("ja")."""
    v = state.get("language", "")
    if isinstance(v, dict):
        return v.get("language", "")
    return v if isinstance(v, str) else ""


def _category_field(state: dict[str, Any]) -> str:
    """Classification: may be a classification dict, or a flattened category str."""
    if "category" in state and isinstance(state["category"], str):
        return state["category"]
    cls = state.get("classification", {})
    if isinstance(cls, dict):
        return cls.get("category", "")
    return ""


def _confidence_field(state: dict[str, Any]) -> float:
    """Classification confidence: classification.confidence, or lang_confidence/classification_confidence."""
    cls = state.get("classification", {})
    if isinstance(cls, dict) and cls.get("confidence") is not None:
        return float(cls.get("confidence", 0))
    if state.get("classification_confidence") is not None:
        return float(state["classification_confidence"])
    return 0.0


def _risk_level_field(state: dict[str, Any]) -> str:
    """Risk level: the level of the risk dict, or a flattened risk_level str."""
    if "risk_level" in state and isinstance(state["risk_level"], str):
        return state["risk_level"]
    risk = state.get("risk", {})
    if isinstance(risk, dict):
        return risk.get("level", "")
    return ""


def save_run_log(state: dict[str, Any]) -> int:
    """Persist the full-flow result of one email to SQLite and each step to JSONL. Returns the run id.

    Compatible with two state shapes:
      - HITL path (build_graph_hitl): language/classification/risk are dicts;
      - Evaluation path (build_graph): node_auto_approve has flattened the fields to str.
    """
    email_id = state.get("email_id", "")
    email_text = state.get("email_text", "")
    lang = _lang_field(state)
    category = _category_field(state)
    confidence = _confidence_field(state)
    risk_level = _risk_level_field(state)
    conn = _conn()
    cur = conn.execute(
        """INSERT INTO agent_runs
           (email_id, email_text, language, category, confidence, risk_level,
            human_decision, final_reply, degraded, timeline_json, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (email_id, email_text[:2000], lang, category,
         confidence, risk_level,
         state.get("human_decision", ""), state.get("final_reply", "")[:4000],
         int(bool(state.get("degraded", False))),
         json.dumps(state.get("timeline", []), ensure_ascii=False),
         time.strftime("%Y-%m-%dT%H:%M:%S")),
    )
    conn.commit()
    run_id = cur.lastrowid
    conn.close()

    # One JSONL record per step
    for step in state.get("timeline", []):
        _append_jsonl({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "run_id": run_id,
            "email_id": email_id,
            "step": step.get("step"),
            "input": step.get("input_summary"),
            "output": step.get("output"),
            "latency_ms": step.get("latency_ms"),
            "degraded": step.get("degraded"),
            "note": step.get("note"),
        })
    return run_id


def recent_runs(limit: int = 20) -> list[dict]:
    conn = _conn()
    rows = conn.execute(
        "SELECT id, email_id, language, category, risk_level, human_decision, "
        "degraded, created_at FROM agent_runs ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    cols = ["id", "email_id", "language", "category", "risk_level",
            "human_decision", "degraded", "created_at"]
    return [dict(zip(cols, r)) for r in rows]


def sqlite_writable() -> bool:
    """For verify: whether SQLite is writable."""
    try:
        conn = _conn()
        conn.execute("CREATE TABLE IF NOT EXISTS _writable_check (x INTEGER)")
        conn.execute("INSERT INTO _writable_check VALUES (1)")
        conn.commit()
        conn.close()
        return True
    except Exception:  # noqa: BLE001
        return False
