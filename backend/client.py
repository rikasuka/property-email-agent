"""Client-side agent client used by the Streamlit frontend (app.py).

Two implementations of one Protocol:
  - DirectAgentClient: in-process. Builds the LangGraph HITL graph (exactly like the current app.py
    init_graph) and drives it with invoke / get_state / Command(resume=). This is the OFFLINE
    standalone mode — no backend process needed, the demo runs out of the box.
  - HttpAgentClient: talks to the FastAPI backend over HTTP. This is the COMMERCIAL-GRADE separated
    mode — Streamlit is a pure frontend, the backend owns LangGraph.

app.py picks one at startup from API_BASE_URL: set it -> Http, unset -> Direct. The two are
behaviorally equivalent (same state shape, same HITL flow), so the rest of app.py (the result panel,
the nonce logic, the four-column approval aid) does not change between modes.

Why a Protocol + two classes instead of a flag: keeps the HTTP call sites explicit and the direct
path unchanged. Each method returns a dict shaped like the pydantic response models (see
backend/schemas.py), so the UI consumes them uniformly.
"""
from __future__ import annotations

import os
from typing import Any, Protocol


class AgentClient(Protocol):
    """The operations the Streamlit UI needs, abstracted over direct-vs-HTTP."""

    def start_review(self, email_text: str, email_id: str = "") -> dict[str, Any]:
        """Start a HITL run. Returns {task_id, status, ...state} (status=paused|done)."""
        ...

    def get_review(self, task_id: str) -> dict[str, Any]:
        """Poll a task. Returns {task_id, status: paused|done|unknown, ...state, final_reply?}."""
        ...

    def resume_review(self, task_id: str, decision: str,
                      edited_draft: str = "") -> dict[str, Any]:
        """Resume with approve/edit/reject. Returns {task_id, status: done, ...state, final_reply}."""
        ...


def make_agent_client() -> AgentClient:
    """Factory: Http if API_BASE_URL is set, else Direct. Read once at app.py startup."""
    base = os.getenv("API_BASE_URL", "").strip()
    if base:
        return HttpAgentClient(base)
    return DirectAgentClient()


# --------------------------------------------------------------------------- #
# Direct (in-process) — offline standalone demo mode
# --------------------------------------------------------------------------- #


class DirectAgentClient:
    """In-process client: builds the HITL graph once and drives it directly.

    This is byte-for-byte the current app.py behavior, just hoisted behind the AgentClient protocol
    so the rest of the UI is mode-agnostic. task_id == thread_id (uuid4), so the direct and HTTP
    modes use the SAME task identity scheme (no behavior fork between modes).
    """

    def __init__(self) -> None:
        # Build the graph + recursion limit exactly as app.py init_graph/_recursion_limit do today.
        from backend.agent import build_graph_for_ui
        import uuid  # noqa: F401 (kept to make the uuid origin explicit alongside _new_task_id)
        self.graph, self.recursion_limit = build_graph_for_ui()

    @staticmethod
    def _new_task_id() -> str:
        import uuid
        return uuid.uuid4().hex

    def _cfg(self, task_id: str) -> dict:
        return {"configurable": {"thread_id": task_id},
                "recursion_limit": self.recursion_limit}

    def start_review(self, email_text: str, email_id: str = "") -> dict[str, Any]:
        from backend.agent import _is_paused_at_human_approval, _state_fields
        task_id = self._new_task_id()
        cfg = self._cfg(task_id)
        self.graph.invoke(
            {"email_text": email_text, "email_id": email_id, "timeline": [], "degraded": False},
            config=cfg,
        )
        snapshot = self.graph.get_state(cfg)
        out = _state_fields(snapshot.values or {})
        out["task_id"] = task_id
        out["status"] = "paused" if _is_paused_at_human_approval(snapshot) else "done"
        return out

    def get_review(self, task_id: str) -> dict[str, Any]:
        from backend.agent import _is_paused_at_human_approval, _state_fields
        cfg = self._cfg(task_id)
        snapshot = self.graph.get_state(cfg)
        values = snapshot.values or {}
        if not values and not getattr(snapshot, "next", ()):
            return {"task_id": task_id, "status": "unknown"}
        out = _state_fields(values)
        out["task_id"] = task_id
        out["status"] = "paused" if _is_paused_at_human_approval(snapshot) else "done"
        out["human_decision"] = values.get("human_decision")
        out["final_reply"] = values.get("final_reply")
        return out

    def resume_review(self, task_id: str, decision: str,
                      edited_draft: str = "") -> dict[str, Any]:
        from backend.agent import _is_paused_at_human_approval, _state_fields
        from langgraph.types import Command
        cfg = self._cfg(task_id)
        snapshot = self.graph.get_state(cfg)
        values = snapshot.values or {}
        if not values and not getattr(snapshot, "next", ()):
            return {"task_id": task_id, "status": "unknown"}
        if _is_paused_at_human_approval(snapshot):
            self.graph.invoke(
                Command(resume={"decision": decision, "edited_draft": edited_draft}),
                config=cfg,
            )
            snapshot = self.graph.get_state(cfg)
            values = snapshot.values or {}
        out = _state_fields(values)
        out["task_id"] = task_id
        out["status"] = "done"
        out["human_decision"] = values.get("human_decision")
        out["final_reply"] = values.get("final_reply")
        return out


# --------------------------------------------------------------------------- #
# HTTP — commercial-grade separated mode
# --------------------------------------------------------------------------- #


class HttpAgentClient:
    """HTTP client for the FastAPI backend. Pure-frontend Streamlit uses this when API_BASE_URL set.

    Uses requests (already a transitive dep; pinned in requirements-lock.txt). Calls block on the
    HTTP round-trip, which is fine in Streamlit: a blocking call in the script run pauses only the
    UI thread, and the backend's sync endpoints run in their own threadpool. A short timeout keeps a
    wedged backend from hanging the demo indefinitely.
    """

    def __init__(self, base_url: str, timeout: float = 120.0) -> None:
        import requests
        self._requests = requests
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, json_body: dict) -> dict[str, Any]:
        r = self._requests.post(f"{self.base}{path}", json=json_body, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def _get(self, path: str) -> dict[str, Any]:
        r = self._requests.get(f"{self.base}{path}", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def start_review(self, email_text: str, email_id: str = "") -> dict[str, Any]:
        return self._post("/api/review", {"email_text": email_text, "email_id": email_id})

    def get_review(self, task_id: str) -> dict[str, Any]:
        return self._get(f"/api/review/{task_id}")

    def resume_review(self, task_id: str, decision: str,
                      edited_draft: str = "") -> dict[str, Any]:
        return self._post(f"/api/review/{task_id}/resume",
                          {"decision": decision, "edited_draft": edited_draft})
