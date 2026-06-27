"""A9 HITL server-side token strong validation: closes the hole where "High re-confirmation lives only in the UI and can be bypassed".

Targets the v1 pain point: v1's High-risk "re-confirmation" was only a [frontend] button-grey /
second-click (high_risk_lock signal to UI). A client that directly sends Command(resume={decision:'approve'})
can [bypass the UI lock] and directly release High-risk emails. A9 pushes validation down to the
[server-side node]: resume must carry the correct HITL_TOKEN (obtained only through the re-confirmation
flow); an incorrect token -> the node forces server_reject (ignoring the client's decision). The UI lock
can no longer be bypassed.

Why [mirror the v1 decision routing] instead of importing it: v1 node_human_approval couples interrupt()
with approve/edit/reject routing inside one function body, and v1 is immutable. interrupt() must be
called inside the node body, so we cannot "validate the token first, then delegate to v1" (v1 would call
interrupt() a second time itself). Therefore this node mirrors v1's payload construction + decision
routing (~6 lines each, same semantics as v1); what is [added] is the token check + the server_reject
branch. HITL_TOKEN_CHECK=off -> no check (= v1 demo behavior); fully toggleable off.

Calibration note (relationship with keigo/risk, to avoid misreading): A9's token gate is an [additional]
server-side check for releasing High-risk items; it does [not replace] v1's existing risk-confidence
rules. v1's actual behavior (src/llm_provider.py:536):
    if level == "High" and conf < 0.6:  →  level = "Medium" + "needs human review"
i.e. within a [single verdict] a High with conf<0.6 is downgraded to Medium -- this is a per-verdict
confidence gate for Judge stability, [not] a min-cap on global confidence (it does not floor all
confidences). A9 sits on top of this: any email still judged High (blocker=True) must carry a valid
HITL_TOKEN to be released (resume=approve); otherwise the server forces reject.
The two layers are orthogonal: the v1 confidence gate (prevents misjudging High) + the A9 token gate
(prevents bypassing the UI lock to release a true High).
"""
from __future__ import annotations

import hmac
import os

from langgraph.types import interrupt


def _expected_token() -> str:
    """HITL_TOKEN_CHECK off -> returns empty (verify always True); on -> reads HITL_TOKEN env (secret not stored in config file)."""
    from .. import config
    config.reload()
    if not config.HITL_TOKEN_CHECK:
        return ""
    return os.getenv("HITL_TOKEN", "")


def verify_hitl_token(payload: dict, expected: str) -> bool:
    """Server-side strong validation: empty expected (check off) -> always True; otherwise payload.hitl_token must pass a constant-time comparison."""
    if not expected:
        return True
    got = str(payload.get("hitl_token", "") or "")
    if not got:
        return False
    return hmac.compare_digest(got, expected)


def node_human_approval_v2(state: dict) -> dict:
    """v1 HITL + server-side token validation. Wrong token -> server_reject (degraded)."""
    draft = state.get("draft", "")
    risk = state.get("risk", {}) or {}
    # payload has the same semantics as v1 (mirrored: v1 is immutable + interrupt/decision coupled, see module docstring)
    payload = {
        "draft": draft,
        "email_ja": state.get("email_ja", ""),
        "risk": risk,
        "high_risk_lock": risk.get("blocker", False),
        "need_token": bool(_expected_token()),     # tell the frontend to carry a token this time
    }
    human = interrupt(payload)

    expected = _expected_token()
    if not verify_hitl_token(human, expected):
        state.setdefault("timeline", []).append({
            "step": "human_approval",
            "input_summary": "token_invalid",
            "output": {"server_reject": True},
            "latency_ms": 0.0, "degraded": True,
            "note": "TOKEN_INVALID→server_reject(A9):High 放行需有效 HITL_TOKEN",
        })
        return {"human_decision": "reject", "human_edited_draft": "",
                "final_reply": "", "degraded": True}

    # token ok -> v1 decision routing (mirrored: approve/edit/reject)
    decision = human.get("decision", "reject")
    if decision == "approve":
        final = draft
    elif decision == "edit":
        final = human.get("edited_draft", draft)
    else:
        final = ""
    state.setdefault("timeline", []).append({
        "step": "human_approval",
        "input_summary": decision,
        "output": {"decision": decision, "final_reply_preview": final[:120]},
        "latency_ms": 0.0, "degraded": False,
        "note": f"human {decision} (token_ok)",
    })
    return {"human_decision": decision, "human_edited_draft": final, "final_reply": final}
