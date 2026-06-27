"""A12 thread_id context engineering: cross-email context persistence for the same tenant/thread.

Targets the v1 pain point: v1 treats each email statelessly (run_email uses thread_id='demo'
or an independent thread each time), so the same tenant is repeatedly asked for information
across emails (previous repair content, already dispatched, already communicated commitments),
and the agent answers from scratch each time. A12 provides a lightweight memory in a [shared
namespace]: reuse v1's CHECKPOINT_DB (checkpoints.sqlite) and open another table
v2_thread_memory in the same DB, [zero new dependencies] (sqlite3 standard library).
SqliteSaver uses its own tables (checkpoints/writes/migrations); this table is independent and
does not touch v1 tables -- reusing the "namespace" means reusing the same DB file + connection
habit, not introducing a second database.

Memory content is persisted only [after PII mask] (tenant name/email/phone -> token), reusing
the same _make_detector from P1-9 (single source of truth). The vault is per-run and not
persisted, so cross-email recall gets [already masked] text ([PII_EMAIL_1] etc.) -- lossless
for classification/context memory (category=Repair, already dispatched), and a closed APPI loop
for real PII.

Honest boundary (P2, must be stated clearly): this layer provides recall/remember + PII gate +
MEMORY_THREAD switch (default off=v1). Recall memory is currently [injected into timeline as
observable] (trace/eval can see the thread_memory step), but [does not yet change the draft
body] -- v1 node_generate has a fixed signature (email_text, category, context, lang) with no
memory parameter, and v1 is immutable; getting memory into the draft requires a v2 generate
node (changing node logic) = a long-term item for A12, not done in P2. mem0 / true long-term
memory is only a long-term note (this layer's zero-dependency sqlite is enough for the
prototype).
"""
from __future__ import annotations

import os
import sqlite3
import time

from .. import config
from ..middleware.pii import _make_detector, _mask_text

_TABLE = "v2_thread_memory"


def _mask_value(value: str) -> str:
    """Reuse the same detector from P1-9 for masking: vault is per-call and not persisted, so recall gets tokenized text."""
    vault = {"by_value": {}, "by_token": {}, "counter": {}}
    return _mask_text(str(value), _make_detector("regex"), vault)


class ThreadStore:
    """Memory store in a separate table of the same DB. Zero new dependencies (sqlite3); does not touch v1's SqliteSaver tables."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or os.getenv("CHECKPOINT_DB", "checkpoints.sqlite")
        self._ensure_table()

    def _ensure_table(self) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                f"""CREATE TABLE IF NOT EXISTS {_TABLE} (
                    thread_id  TEXT NOT NULL,
                    key        TEXT NOT NULL,
                    value      TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (thread_id, key)
                )"""
            )
            conn.commit()
        finally:
            conn.close()

    def remember(self, thread_id: str, key: str, value) -> None:
        """Write a single [already masked] memory entry (INSERT OR REPLACE)."""
        masked = _mask_value(value)
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                f"INSERT OR REPLACE INTO {_TABLE} (thread_id, key, value, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (thread_id, key, masked, ts),
            )
            conn.commit()
        finally:
            conn.close()

    def recall(self, thread_id: str) -> dict[str, str]:
        """Read all memory for this thread (already masked). Unknown thread -> empty dict."""
        conn = sqlite3.connect(self.db_path)
        try:
            rows = conn.execute(
                f"SELECT key, value FROM {_TABLE} WHERE thread_id = ?", (thread_id,)
            ).fetchall()
        finally:
            conn.close()
        return {k: v for k, v in rows}

    def forget(self, thread_id: str) -> int:
        """Clear all memory for this thread (test/compliance purge). Returns the number of deleted rows."""
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.execute(f"DELETE FROM {_TABLE} WHERE thread_id = ?", (thread_id,))
            conn.commit()
            return cur.rowcount
        finally:
            conn.close()

    def update_from_run(self, thread_id: str, state: dict) -> dict[str, str]:
        """Extract key points from the state of a finished run (category/risk/reply summary) and record them. Returns the written dict."""
        captured: dict[str, str] = {}

        cls = state.get("classification") or state.get("category")
        cat = cls.get("category") if isinstance(cls, dict) else cls
        if cat:
            captured["category"] = str(cat)

        risk = state.get("risk") or {}
        rlevel = risk.get("level") if isinstance(risk, dict) else risk
        if rlevel:
            captured["last_risk"] = str(rlevel)

        final = state.get("final_reply") or state.get("draft") or ""
        if final:
            captured["last_reply"] = str(final)[:80]

        for k, v in captured.items():
            self.remember(thread_id, k, v)
        return captured


# --------------------------------------------------------------------------- #
# Switch facade: MEMORY_THREAD=off -> no-op (=v1 with no memory)
# --------------------------------------------------------------------------- #

def recall_thread_memory(thread_id: str) -> dict[str, str]:
    """Read thread memory. MEMORY_THREAD=off -> return {} (=v1)."""
    config.reload()
    if not config.MEMORY_THREAD:
        return {}
    return ThreadStore().recall(thread_id)


def capture_thread_memory(thread_id: str, state: dict) -> dict[str, str]:
    """Record key points after finishing a run. MEMORY_THREAD=off -> no write, return {} (=v1)."""
    config.reload()
    if not config.MEMORY_THREAD:
        return {}
    return ThreadStore().update_from_run(thread_id, state)


def memory_timeline_note(mem: dict[str, str]) -> dict | None:
    """Wrap the recall memory into a timeline step (observable: trace/eval sees thread_memory)."""
    if not mem:
        return None
    return {
        "step": "thread_memory",
        "input_summary": "recall",
        "output": {"keys": list(mem), "masked": True},
        "latency_ms": 0.0,
        "note": f"A12 recall {len(mem)} key(s) [masked]; not yet in draft (v1 generate 签名固定)",
    }
