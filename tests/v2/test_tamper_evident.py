"""P2 / A14 tamper-evident lite audit log.

Invariants:
1. merkle_root: empty -> GENESIS; single leaf -> itself; two leaves -> sha(l1+l2); odd leaf duplicated with itself.
2. append atomic write (WAL + transaction); consecutive appends form a chain (prev = previous this).
3. journal_mode=WAL (P0-5 incident: fix for the non-atomic chain).
4. seal writes ROOT; verify_root ok.
5. tamper event_json -> verify broken_at (recomputed chain hash mismatch).
6. tamper this_hash -> verify broken_at.
7. [Value of the external anchor]: consistently re-forge two DB rows (chain-internally consistent) but the append-only file is unchanged -> verify reports
   anchor_divergence (ok=False) -- this is the reason audit.chain exists.
8. save_run_log_v2: off -> only call v1 (audit=None); on -> anchor into tamper-evident, v1 still called.

Honesty boundary (written in the module docstring): crash / single-point tampering is detectable; it does NOT hold against an attacker with [DB+chain dual-write] power
(requires external anchoring to WORM / offsite). This test only verifies the "falsifiable" layer.
"""
from __future__ import annotations

import pathlib
import sqlite3
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2.audit.tamper_evident import TamperEvidentLog, merkle_root, _sha, _GENESIS


# ---------------- merkle_root ----------------

def test_merkle_empty_is_genesis():
    assert merkle_root([]) == _GENESIS


def test_merkle_single_leaf_is_self():
    assert merkle_root(["abc"]) == "abc"


def test_merkle_two_leaves():
    import hashlib
    assert merkle_root(["a", "b"]) == hashlib.sha256(b"ab").hexdigest()


def test_merkle_odd_duplicates_last():
    """Odd leaves: the last leaf is duplicated with itself. 3 leaves = merkle([sha(a+b), sha(c+c)])."""
    import hashlib
    h_ab = hashlib.sha256(b"ab").hexdigest()
    h_cc = hashlib.sha256(b"cc").hexdigest()
    assert merkle_root(["a", "b", "c"]) == hashlib.sha256((h_ab + h_cc).encode()).hexdigest()


# ---------------- TamperEvidentLog ----------------

def _log(tmp_path):
    return TamperEvidentLog(
        db_path=str(tmp_path / "audit.sqlite"),
        chain_path=str(tmp_path / "audit.chain"),
    )


def test_append_and_verify_clean(tmp_path):
    log = _log(tmp_path)
    log.append({"email_id": "e1", "category": "Repair"})
    v = log.verify()
    assert v["ok"] is True
    assert v["count"] == 1
    assert v["broken_at"] is None


def test_chain_continuity(tmp_path):
    log = _log(tmp_path)
    log.append({"i": 1})
    log.append({"i": 2})
    log.append({"i": 3})
    rows = log._all_records()
    assert rows[0][2] == _GENESIS                       # prev = genesis
    assert rows[1][2] == rows[0][3]                     # prev = previous this
    assert rows[2][2] == rows[1][3]
    assert log.verify()["ok"] is True


def test_wal_journal_mode(tmp_path):
    """P0-5 incident fix: writes go through WAL."""
    log = _log(tmp_path)
    log.append({"x": 1})
    conn = sqlite3.connect(log.db_path)
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()
    assert mode.lower() == "wal"


def test_seal_and_verify_root(tmp_path):
    log = _log(tmp_path)
    log.append({"i": 1})
    log.append({"i": 2})
    root = log.seal()
    assert isinstance(root, str) and len(root) == 64
    vr = log.verify_root()
    assert vr["sealed"] is True and vr["ok"] is True


def test_tamper_event_json_detected(tmp_path):
    log = _log(tmp_path)
    log.append({"email_id": "e1", "category": "Repair"})
    # directly modify the DB body (do not change the hash)
    conn = sqlite3.connect(log.db_path)
    try:
        conn.execute("UPDATE v2_audit_event SET event_json=? WHERE seq=1",
                     ('{"email_id": "e1", "category": "FORGED"}',))
        conn.commit()
    finally:
        conn.close()
    v = log.verify()
    assert v["ok"] is False
    assert v["broken_at"] == 1


def test_tamper_hash_detected(tmp_path):
    log = _log(tmp_path)
    log.append({"i": 1})
    conn = sqlite3.connect(log.db_path)
    try:
        conn.execute("UPDATE v2_audit_event SET this_hash='tampered' WHERE seq=1")
        conn.commit()
    finally:
        conn.close()
    v = log.verify()
    assert v["ok"] is False and v["broken_at"] == 1


def test_external_anchor_catches_consistent_db_forgery(tmp_path):
    """[Core value of the external anchor]: two DB rows are consistently re-forged (chain-internally consistent), but audit.chain is unchanged ->
    chain verify passes, anchor_divergence catches it. Proves the append-only file is not just decoration."""
    log = _log(tmp_path)
    log.append({"i": 1})
    log.append({"i": 2})
    old = [r[3] for r in log._all_records()]           # original this_hash (already in audit.chain)

    conn = sqlite3.connect(log.db_path)
    try:
        # consistently re-forge seq1: swap body + recompute hash
        new_json = '{"i": 1, "forged": true}'
        h1 = _sha(f"1|{_GENESIS}|{new_json}")
        conn.execute("UPDATE v2_audit_event SET event_json=?, this_hash=? WHERE seq=1",
                     (new_json, h1))
        # seq2 prev changed to new h1, body unchanged, recompute this
        new_json2 = '{"i": 2}'
        h2 = _sha(f"2|{h1}|{new_json2}")
        conn.execute("UPDATE v2_audit_event SET prev_hash=?, this_hash=? WHERE seq=2",
                     (h1, h2))
        conn.commit()
    finally:
        conn.close()

    v = log.verify()
    assert v["ok"] is False
    assert v["anchor_divergence_at"] in (1, 2)          # external anchor does not match the post-forge hash
    assert old != [h1, h2]                               # actually changed


# ---------------- save_run_log_v2 facade ----------------

def test_save_run_log_v2_off_is_v1_only(monkeypatch, tmp_path):
    """AUDIT_TAMPERPROOF=off -> only call v1 save_run_log, audit=None."""
    monkeypatch.setenv("AUDIT_TAMPERPROOF", "0")
    monkeypatch.setenv("AUDIT_DB", str(tmp_path / "a.sqlite"))
    monkeypatch.setenv("AUDIT_CHAIN", str(tmp_path / "a.chain"))
    import src.db as db
    called = {"n": 0}
    def fake_save(state):
        called["n"] += 1
        return 42
    monkeypatch.setattr(db, "save_run_log", fake_save)
    from src.v2.audit.tamper_evident import save_run_log_v2
    out = save_run_log_v2({"email_id": "e1", "classification": {"category": "Repair"},
                           "risk": {"level": "High"}})
    assert called["n"] == 1                             # v1 still called
    assert out["v1_row"] == 42
    assert out["audit"] is None                         # off -> no anchoring


def test_save_run_log_v2_on_anchors(monkeypatch, tmp_path):
    """AUDIT_TAMPERPROOF=on -> v1 still called, and anchored into tamper-evident (audit not None, verify ok)."""
    monkeypatch.setenv("AUDIT_TAMPERPROOF", "1")
    monkeypatch.setenv("AUDIT_DB", str(tmp_path / "a.sqlite"))
    monkeypatch.setenv("AUDIT_CHAIN", str(tmp_path / "a.chain"))
    import src.db as db
    monkeypatch.setattr(db, "save_run_log", lambda state: 7)
    from src.v2.audit.tamper_evident import save_run_log_v2
    out = save_run_log_v2({"email_id": "e1", "classification": {"category": "Rent"},
                           "risk": {"level": "Low"}})
    assert out["v1_row"] == 7
    assert out["audit"] is not None
    assert out["audit"]["event"]["category"] == "Rent"
    log = TamperEvidentLog(db_path=str(tmp_path / "a.sqlite"),
                           chain_path=str(tmp_path / "a.chain"))
    assert log.verify()["ok"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
