"""P1-12 / A9: HITL server-side token strong validation.

Invariants:
1. verify_hitl_token: expected empty (check off) -> always True; non-empty -> constant-time comparison.
2. node_human_approval_v2, check off -> decision honored (= v1 demo behavior).
3. check on + correct token -> approve/edit/reject honored (mirrors v1 routing).
4. check on + wrong/missing token -> server_reject (final_reply="", degraded=True), timeline records TOKEN_INVALID.
5. build_graph_v2_hitl: HITL_TOKEN_CHECK=on -> uses node_human_approval_v2; off -> uses v1 node_human_approval.

Honesty boundary: v1's High "double confirmation" only exists in the UI (high_risk_lock signal); a client that directly sends Command(resume=approve) can bypass the UI lock.
A9 pushes validation down to the server-side node: resume must carry the correct HITL_TOKEN, and a wrong token forces reject. When the check is off, it degrades to the v1 demo.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2.nodes import hitl_secure


# ---------------- verify_hitl_token ----------------

def test_verify_off_always_true():
    """expected='' (check off) -> any payload passes (always True, = v1 no validation)."""
    assert hitl_secure.verify_hitl_token({}, "") is True
    assert hitl_secure.verify_hitl_token({"hitl_token": "whatever"}, "") is True
    assert hitl_secure.verify_hitl_token({"hitl_token": ""}, "") is True


def test_verify_on_valid():
    assert hitl_secure.verify_hitl_token({"hitl_token": "TOK"}, "TOK") is True


def test_verify_on_invalid():
    """wrong token -> False; missing token -> False."""
    assert hitl_secure.verify_hitl_token({"hitl_token": "WRONG"}, "TOK") is False
    assert hitl_secure.verify_hitl_token({}, "TOK") is False
    assert hitl_secure.verify_hitl_token({"hitl_token": ""}, "TOK") is False


def test_verify_constant_time_string_safe():
    """hmac.compare_digest accepts str; unequal lengths return False directly (no exception)."""
    assert hitl_secure.verify_hitl_token({"hitl_token": "TOK"}, "TOOLONGTOKEN") is False
    assert hitl_secure.verify_hitl_token({"hitl_token": "TOOLONGTOKEN"}, "TOK") is False


# ---------------- node_human_approval_v2 ----------------

def _call_node(monkeypatch, resume, *, check_on, expected_token):
    """Run node_human_approval_v2 with interrupt stubbed to resume; returns (out, state)."""
    monkeypatch.setenv("HITL_TOKEN_CHECK", "1" if check_on else "0")
    if expected_token:
        monkeypatch.setenv("HITL_TOKEN", expected_token)
    else:
        monkeypatch.delenv("HITL_TOKEN", raising=False)
    monkeypatch.setattr(hitl_secure, "interrupt", lambda payload: resume)
    state = {"draft": "draft text", "email_ja": "メール本文",
             "risk": {"level": "High", "blocker": True}, "timeline": []}
    out = hitl_secure.node_human_approval_v2(state)
    return out, state


def test_node_check_off_honors_approve(monkeypatch):
    """check off -> no validation, approve honored (final=draft)."""
    out, state = _call_node(monkeypatch, {"decision": "approve"}, check_on=False, expected_token="")
    assert out["human_decision"] == "approve"
    assert out["final_reply"] == "draft text"
    assert out.get("degraded", False) is False


def test_node_check_off_honors_reject(monkeypatch):
    out, _ = _call_node(monkeypatch, {"decision": "reject"}, check_on=False, expected_token="")
    assert out["human_decision"] == "reject"
    assert out["final_reply"] == ""


def test_node_check_on_valid_token_honors_decision(monkeypatch):
    """check on + correct token -> approve/edit/reject all honored."""
    out, _ = _call_node(monkeypatch, {"decision": "approve", "hitl_token": "TOK"},
                        check_on=True, expected_token="TOK")
    assert out["human_decision"] == "approve"
    assert out["final_reply"] == "draft text"
    assert out.get("degraded", False) is False

    out, _ = _call_node(monkeypatch, {"decision": "edit", "edited_draft": "EDITED", "hitl_token": "TOK"},
                        check_on=True, expected_token="TOK")
    assert out["human_decision"] == "edit"
    assert out["final_reply"] == "EDITED"


def test_node_check_on_invalid_token_forces_server_reject(monkeypatch):
    """check on + wrong token -> server_reject: final='', degraded=True, timeline records TOKEN_INVALID."""
    out, state = _call_node(monkeypatch, {"decision": "approve", "hitl_token": "WRONG"},
                            check_on=True, expected_token="TOK")
    assert out["human_decision"] == "reject"          # client approve overridden
    assert out["final_reply"] == ""
    assert out["degraded"] is True
    assert any("TOKEN_INVALID" in (e.get("note", "")) for e in state["timeline"])


def test_node_check_on_missing_token_forces_server_reject(monkeypatch):
    """check on + resume without token -> server_reject."""
    out, _ = _call_node(monkeypatch, {"decision": "approve"}, check_on=True, expected_token="TOK")
    assert out["human_decision"] == "reject"
    assert out["degraded"] is True


def test_node_payload_announces_need_token(monkeypatch):
    """check on -> interrupt payload carries need_token=True (tells the frontend to send a token)."""
    seen = {}
    def cap(payload):
        seen.update(payload)
        return {"decision": "approve", "hitl_token": "TOK"}
    monkeypatch.setenv("HITL_TOKEN_CHECK", "1")
    monkeypatch.setenv("HITL_TOKEN", "TOK")
    monkeypatch.setattr(hitl_secure, "interrupt", cap)
    hitl_secure.node_human_approval_v2({"draft": "d", "email_ja": "", "risk": {}, "timeline": []})
    assert seen.get("need_token") is True
    assert seen["draft"] == "d"


# ---------------- graph wiring ----------------

def test_graph_hitl_uses_v2_node_when_check_on(monkeypatch):
    monkeypatch.setenv("HITL_TOKEN_CHECK", "1")
    from src.v2 import graph as G
    captured = {}

    def fake(approval_node):
        captured["node"] = approval_node

        class _Fake:
            def compile(self, **kw):
                return object()
        return _Fake()
    monkeypatch.setattr(G, "_build_v2_common", fake)
    G.build_graph_v2_hitl()
    assert captured["node"] is hitl_secure.node_human_approval_v2


def test_graph_hitl_uses_v1_node_when_check_off(monkeypatch):
    monkeypatch.setenv("HITL_TOKEN_CHECK", "0")
    from src.v2 import graph as G
    from src.workflow import node_human_approval
    captured = {}

    def fake(approval_node):
        captured["node"] = approval_node

        class _Fake:
            def compile(self, **kw):
                return object()
        return _Fake()
    monkeypatch.setattr(G, "_build_v2_common", fake)
    G.build_graph_v2_hitl()
    assert captured["node"] is node_human_approval      # check off = v1 demo


# ---------------- adaptive HITL: always-v2 (KeyError-draft regression) ----------------

def test_node_v2_no_draft_resume_does_not_crash(monkeypatch):
    """Regression for the HITL resume KeyError-draft crash. On short-circuit-to-human_approval paths
    (injection-blocked via after_injection_guard, or low-confidence via after_classify) the graph
    skips `generate`, so the state has NO draft channel. v1 node_human_approval hard-indexes
    state["draft"] on the resume path (src/workflow.py:203,205) -> KeyError, crashing the demo live;
    node_human_approval_v2 reads via .get, so approve yields an empty reply instead of crashing. The
    adaptive HITL builder now always wires v2 (see test_adaptive_hitl_always_wires_v2_node)."""
    monkeypatch.setenv("HITL_TOKEN_CHECK", "0")
    monkeypatch.delenv("HITL_TOKEN", raising=False)
    monkeypatch.setattr(hitl_secure, "interrupt", lambda payload: {"decision": "approve"})
    # NO 'draft' key at all -- mirrors the injection-blocked / low-confidence short-circuit
    state = {"email_ja": "", "risk": {}, "timeline": []}
    out = hitl_secure.node_human_approval_v2(state)
    assert out["human_decision"] == "approve"
    assert out["final_reply"] == ""            # graceful empty, NOT a KeyError
    assert out.get("degraded", False) is False


def test_adaptive_hitl_always_wires_v2_node(monkeypatch):
    """Regression: build_graph_v2_adaptive_hitl ALWAYS wires node_human_approval_v2, even with
    HITL_TOKEN_CHECK=off. Previously it selected v1 node_human_approval off-check, whose state["draft"]
    hard-index crashes the resume of injection-blocked / low-confidence emails. (The frozen off-path
    build_graph_v2_hitl still selects v1 off-check and retains this pre-existing crash; only the
    adaptive path -- the one the UI exercises -- is fixed.)"""
    monkeypatch.setenv("HITL_TOKEN_CHECK", "0")
    import src.v2.agentic.adaptive as A
    captured = {}

    def fake(approval_node):
        captured["node"] = approval_node

        class _Fake:
            def compile(self, **kw):
                return object()
        return _Fake()
    monkeypatch.setattr(A, "_build_adaptive_common", fake)
    A.build_graph_v2_adaptive_hitl()
    assert captured["node"] is hitl_secure.node_human_approval_v2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
