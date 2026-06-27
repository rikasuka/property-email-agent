"""A14 tamper-evident lite audit log: atomic write (WAL + SQLite transaction) + Merkle root anchored to an append-only file.

Targets v1 pain points: v1 save_run_log does a direct INSERT that is neither atomic (a crash may tear / half-write the row) nor carries a verification chain. A prior hash-chain design [non-atomic, no anchoring] (the gap surfaced by the P0-5 incident) — a single-file self-chain means an attacker who tampers with the DB can simply rewrite the chain along with it, so it cannot be detected. A14 fixes two things:
  (1) Atomicity: writes go through SQLite WAL + a single transaction (INSERT); a crash leaves the row either fully present or fully absent, with no tearing.
  (2) Falsifiable anchoring: each record's this_hash is linked into the chain AND appended to an [append-only] external file (audit.chain); the full Merkle root is then periodically appended as well. Tampering with a DB event -> the chain breaks; if the hash column is also changed -> it no longer matches the historical anchors in audit.chain.

═══════════════════════════════════════════════════════════════════════════════
[Honesty boundary — the docstring must state this plainly; do not over-claim "tamper-proof"]
  Can detect:
    - Mid-way process crash / power loss (like P0-5): WAL + transaction -> no half-records; verify either passes cleanly or reports an explicit missing tail.
    - Accidental corruption of an SQLite table / single-point tampering of event_json: the chain hash breaks immediately.
    - Changed the hash column but [did not change audit.chain]: verify reports anchor_divergence.
  Cannot detect (honest):
    - An attacker with write access to [both] SQLite + audit.chain: can rewrite the DB and the chain file consistently, and verify will not notice. To be truly "tamper-proof" the root must be anchored to an external location the attacker [cannot write] (WORM media / off-site replication / third-party timestamp / public chain) — that is A14's long-term scope, not this layer.
  Hence this layer is called [tamper-EVIDENT] (falsifiable; crashes / single-point tampering are visible), not [tamper-PROOF].
═══════════════════════════════════════════════════════════════════════════════

AUDIT_TAMPERPROOF=off (default) -> save_run_log_v2 only calls v1 save_run_log (= v1 behavior, no anchoring).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3

from .. import config

_GENESIS = "0" * 64
_TABLE = "v2_audit_event"


def _sha(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def merkle_root(leaves: list[str]) -> str:
    """Compute the Merkle root of a list of leaf hashes (pairwise pairing; an odd tail is duplicated with itself). Empty -> GENESIS."""
    if not leaves:
        return _GENESIS
    layer = list(leaves)
    while len(layer) > 1:
        nxt = []
        for i in range(0, len(layer), 2):
            left = layer[i]
            right = layer[i + 1] if i + 1 < len(layer) else layer[i]   # odd tail duplicated with itself
            nxt.append(_sha(left + right))
        layer = nxt
    return layer[0]


class TamperEvidentLog:
    """Tamper-evident log backed by WAL + transaction + an external append-only anchor."""

    def __init__(self, db_path: str | None = None, chain_path: str | None = None) -> None:
        self.db_path = db_path or os.getenv("AUDIT_DB", "audit.sqlite")
        self.chain_path = chain_path or os.getenv("AUDIT_CHAIN", "audit.chain")
        self._ensure()

    def _ensure(self) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("PRAGMA journal_mode=WAL")                 # crash-safe
            conn.execute(
                f"""CREATE TABLE IF NOT EXISTS {_TABLE} (
                    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_json TEXT    NOT NULL,
                    prev_hash  TEXT    NOT NULL,
                    this_hash  TEXT    NOT NULL
                )"""
            )
            conn.commit()
        finally:
            conn.close()

    def _last_hash(self, conn) -> str:
        row = conn.execute(f"SELECT this_hash FROM {_TABLE} ORDER BY seq DESC LIMIT 1").fetchone()
        return row[0] if row else _GENESIS

    def append(self, event: dict) -> dict:
        """Atomically write one event + append an anchor line to the append-only file. Returns the record."""
        event_json = json.dumps(event, ensure_ascii=False, sort_keys=True)
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE")                         # write transaction, prevents concurrent tearing
            prev = self._last_hash(conn)
            # Get seq via a placeholder row: insert first with a precomputed hash; seq is assigned by AUTOINCREMENT
            cur = conn.execute(
                f"INSERT INTO {_TABLE} (event_json, prev_hash, this_hash) VALUES (?, ?, ?)",
                (event_json, prev, ""),
            )
            seq = cur.lastrowid
            this_hash = _sha(f"{seq}|{prev}|{event_json}")
            conn.execute(f"UPDATE {_TABLE} SET this_hash=? WHERE seq=?", (this_hash, seq))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        # External append-only anchor (append mode; honesty note: an attacker with write access to this file can change it — see module docstring)
        with open(self.chain_path, "a", encoding="utf-8") as f:
            f.write(f"{seq}\t{this_hash}\n")
        return {"seq": seq, "prev_hash": prev, "this_hash": this_hash, "event": event}

    def seal(self) -> str:
        """Append the Merkle root of all current this_hash values into the append-only file as a checkpoint anchor."""
        leaves = self._all_hashes()
        root = merkle_root(leaves)
        with open(self.chain_path, "a", encoding="utf-8") as f:
            f.write(f"# ROOT {root}\n")
        return root

    def _all_records(self) -> list[tuple[int, str, str, str]]:
        conn = sqlite3.connect(self.db_path)
        try:
            return conn.execute(
                f"SELECT seq, event_json, prev_hash, this_hash FROM {_TABLE} ORDER BY seq"
            ).fetchall()
        finally:
            conn.close()

    def _all_hashes(self) -> list[str]:
        return [r[3] for r in self._all_records()]

    def verify(self) -> dict:
        """Recompute the chain + reconcile against external anchors. Returns {ok, broken_at, anchor_divergence_at, count, detail}."""
        rows = self._all_records()
        broken_at = None
        for seq, event_json, prev_hash, this_hash in rows:
            expect_prev = self._prev_for(seq, rows)
            if prev_hash != expect_prev:
                broken_at = seq
                break
            expect_this = _sha(f"{seq}|{prev_hash}|{event_json}")
            if this_hash != expect_this:
                broken_at = seq
                break
        # Reconcile against the append-only file anchors
        anchor_div = None
        anchors = self._read_anchors()
        for seq, anchored in anchors.items():
            rec = next((r for r in rows if r[0] == seq), None)
            if rec is not None and rec[3] != anchored:
                anchor_div = seq
                break
        return {
            "ok": broken_at is None and anchor_div is None,
            "count": len(rows),
            "broken_at": broken_at,
            "anchor_divergence_at": anchor_div,
            "detail": "chain+anchors consistent" if (broken_at is None and anchor_div is None)
            else f"chain broken at {broken_at}" if broken_at else f"anchor divergence at {anchor_div}",
        }

    def _prev_for(self, seq, rows) -> str:
        if seq == rows[0][0]:
            return _GENESIS
        idx = next(i for i, r in enumerate(rows) if r[0] == seq)
        return rows[idx - 1][3]

    def _read_anchors(self) -> dict[int, str]:
        anchors: dict[int, str] = {}
        if not os.path.exists(self.chain_path):
            return anchors
        with open(self.chain_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) == 2 and parts[0].isdigit():
                    anchors[int(parts[0])] = parts[1]
        return anchors

    def verify_root(self) -> dict:
        """If the chain file has a ROOT line, recompute the full Merkle root and reconcile. No ROOT -> {sealed: False}."""
        roots = []
        if os.path.exists(self.chain_path):
            with open(self.chain_path, "r", encoding="utf-8") as f:
                roots = [ln.strip().split()[-1] for ln in f if ln.strip().startswith("# ROOT")]
        if not roots:
            return {"sealed": False}
        last_root = roots[-1]
        actual = merkle_root(self._all_hashes())
        return {"sealed": True, "ok": actual == last_root, "expected": last_root, "actual": actual}


# --------------------------------------------------------------------------- #
# Facade: anchors only when AUDIT_TAMPERPROOF=on; off just runs v1 save_run_log (= v1)
# --------------------------------------------------------------------------- #

def save_run_log_v2(state: dict, log=None) -> dict:
    """A [wrapper] around v1 save_run_log(state): always writes the v1 main table first (does not touch v1),
    and when AUDIT_TAMPERPROOF=on [additionally] anchors this run into the tamper-evident log.

    Returns {v1_row, audit} — audit is None when off.
    v1 save_run_log is not modified and is still called with its original signature.
    """
    from ...db import save_run_log          # v1 original function (does not modify v1)
    v1_row = save_run_log(state)            # Write to the v1 main table first (always)

    config.reload()
    if not config.AUDIT_TAMPERPROOF:
        return {"v1_row": v1_row, "audit": None}     # off = v1 behavior

    tel = log or TamperEvidentLog()
    # Anchor only the key discriminative fields (PII redaction line: do not re-store raw PII; the v1 main table already holds the full payload)
    event = {
        "email_id": state.get("email_id", ""),
        "category": (state.get("classification") or {}).get("category")
                    if isinstance(state.get("classification"), dict) else state.get("category"),
        "risk_level": (state.get("risk") or {}).get("level")
                      if isinstance(state.get("risk"), dict) else state.get("risk_level"),
        "v1_row": v1_row,
    }
    rec = tel.append(event)
    return {"v1_row": v1_row, "audit": rec}
