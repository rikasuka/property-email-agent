"""P1→P2 / A12 thread_id context engineering memory store.

Invariants:
1. ThreadStore opens a separate v2_thread_memory table in the same DB as CHECKPOINT_DB (zero new deps: sqlite3 only).
2. remember/recall round-trip; recall of an unknown thread → {}.
3. Memory content is PII-masked before persisting: email → [PII_EMAIL_*]; plaintext is absent from recalled values.
4. update_from_run extracts category/risk/reply summary from state and records it.
5. forget clears.
6. MEMORY_THREAD=off → recall/capture are both no-ops (=v1 no memory).
7. memory_timeline_note wraps into an observable timeline step (empty memory → None).

Honest boundary (P2): recalled memory is observable in the timeline but does NOT enter the draft -- the v1 node_generate
signature (email_text/category/context/lang) has no memory param and v1 is immutable; entering the draft requires a v2 generate node (A12 long-term).
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2.memory import thread_store as ts


def _db(monkeypatch, tmp_path):
    p = str(tmp_path / "mem.sqlite")
    monkeypatch.setenv("CHECKPOINT_DB", p)
    return p


def test_store_creates_table_in_checkpoint_namespace(monkeypatch, tmp_path):
    """Table is created in the same file as CHECKPOINT_DB; zero new deps (sqlite3 reads it directly)."""
    p = _db(monkeypatch, tmp_path)
    s = ts.ThreadStore()
    assert pathlib.Path(p).exists()
    import sqlite3
    conn = sqlite3.connect(p)
    try:
        names = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    finally:
        conn.close()
    assert "v2_thread_memory" in names          # reuses the namespace of the same DB file


def test_remember_recall_roundtrip(monkeypatch, tmp_path):
    _db(monkeypatch, tmp_path)
    s = ts.ThreadStore()
    s.remember("T-1001", "category", "Repair")
    out = s.recall("T-1001")
    assert out["category"] == "Repair"


def test_recall_unknown_thread_empty(monkeypatch, tmp_path):
    _db(monkeypatch, tmp_path)
    assert ts.ThreadStore().recall("never-seen") == {}


def test_memory_pii_masked_before_persist(monkeypatch, tmp_path):
    """Email is masked before persisting: recall value contains [PII_EMAIL_*]; plaintext is absent."""
    _db(monkeypatch, tmp_path)
    s = ts.ThreadStore()
    s.remember("T-1001", "note", " tenant email tanaka@example.com reported leak ")
    out = s.recall("T-1001")["note"]
    assert "tanaka@example.com" not in out            # plaintext not persisted (APPI closed loop)
    assert "[PII_EMAIL_" in out                        # masking token present


def test_update_from_run_captures_state(monkeypatch, tmp_path):
    _db(monkeypatch, tmp_path)
    s = ts.ThreadStore()
    state = {"classification": {"category": "Rent"},
             "risk": {"level": "Medium", "blocker": False},
             "final_reply": "ご連絡ありがとうございます。" * 3}
    cap = s.update_from_run("T-1001", state)
    assert cap["category"] == "Rent"
    assert cap["last_risk"] == "Medium"
    assert cap["last_reply"].startswith("ご連絡") and len(cap["last_reply"]) <= 80
    rec = s.recall("T-1001")
    assert rec["category"] == "Rent"
    assert rec["last_risk"] == "Medium"


def test_forget_clears(monkeypatch, tmp_path):
    _db(monkeypatch, tmp_path)
    s = ts.ThreadStore()
    s.remember("T-1001", "category", "Repair")
    assert s.recall("T-1001")
    n = s.forget("T-1001")
    assert n >= 1
    assert s.recall("T-1001") == {}


def test_threads_isolated(monkeypatch, tmp_path):
    _db(monkeypatch, tmp_path)
    s = ts.ThreadStore()
    s.remember("T-A", "category", "Repair")
    s.remember("T-B", "category", "Rent")
    assert s.recall("T-A")["category"] == "Repair"
    assert s.recall("T-B")["category"] == "Rent"      # mutually isolated


def test_switch_off_is_v1_noop(monkeypatch, tmp_path):
    """MEMORY_THREAD=off → recall/capture are both no-ops (=v1)."""
    _db(monkeypatch, tmp_path)
    monkeypatch.setenv("MEMORY_THREAD", "0")
    state = {"classification": {"category": "Repair"}, "risk": {"level": "High"},
             "final_reply": "draft"}
    assert ts.recall_thread_memory("T-1001") == {}
    assert ts.capture_thread_memory("T-1001", state) == {}
    # when off, capture must not persist any row
    assert ts.ThreadStore().recall("T-1001") == {}


def test_switch_on_capture_then_recall(monkeypatch, tmp_path):
    _db(monkeypatch, tmp_path)
    monkeypatch.setenv("MEMORY_THREAD", "1")
    state = {"classification": {"category": "Complaint"}, "risk": {"level": "High"},
             "final_reply": "we apologize"}
    ts.capture_thread_memory("T-1002", state)
    rec = ts.recall_thread_memory("T-1002")
    assert rec.get("category") == "Complaint"
    assert rec.get("last_risk") == "High"


def test_memory_timeline_note_shape():
    note = ts.memory_timeline_note({"category": "Repair", "last_risk": "High"})
    assert note["step"] == "thread_memory"
    assert set(note["output"]["keys"]) == {"category", "last_risk"}
    assert note["output"]["masked"] is True
    assert "not yet in draft" in note["note"]            # honest boundary written into note


def test_memory_timeline_note_empty_is_none():
    assert ts.memory_timeline_note({}) is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
