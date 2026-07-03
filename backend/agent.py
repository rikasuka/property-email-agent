"""AgentBackend — the service layer that wraps the LangGraph workflow behind the REST API.

This is the ONLY module that imports LangGraph / the frozen src/ nodes. Routers and the HTTP
client never touch the graph directly, so the API surface is stable even if the graph changes.

Design (all load-bearing facts verified in the main loop before this file was written):

1. ONE compiled graph, built once at backend startup and cached on self. The SqliteSaver
   checkpointer (sqlite3 + check_same_thread=False) is confirmed thread-safe via its internal
   threading.Lock (site-packages/langgraph/checkpoint/sqlite/__init__.py:55 docstring: "does not
   scale to multiple threads" = it serializes via a lock, not that it corrupts). So a single
   process + uvicorn --workers 1 is a correct, thread-safe demo deployment.

2. task_id == LangGraph thread_id. The SERVER generates it (uuid4). The SqliteSaver IS the task
   store — there is no separate in-memory task dict, so tasks survive a backend restart (state
   lives in checkpoints.sqlite). This is why GET /api/review/{id} can poll: it just calls
   graph.get_state({configurable:{thread_id:id}}).

3. interrupt() RETURNS at the boundary (does not block) — app.py:325-331 already relies on this.
   POST /api/review does: invoke(inputs) -> get_state(cfg) -> inspect snapshot.next. status="paused"
   iff "human_approval" is in snapshot.next; otherwise status="done" (no-HITL short-circuit, e.g.
   injection-block or low-confidence routed straight to human_approval AND already resumed).

4. The HITL payload data (draft / draft_ja / email_ja / risk) is read from snapshot.values (written
   by the pre-interrupt nodes), NOT from snapshot.tasks[].interrupts[].value. high_risk_lock =
   risk["blocker"]. This matches how app.py renders the panel today.

5. Resume is IDEMPOTENT: if the thread is already past the interrupt (snapshot.next has no
   human_approval), return the current state without re-invoking. This makes a double-click / retry
   safe (no state corruption, no re-running the whole graph).

6. BGE cross-request deadlock (DEPLOY.md §6.1) is FIXED at the FastAPI lifespan (app.py), which
   calls _preload_bge_if_enabled() BEFORE building this graph / serving any request. That establishes
   a process-wide BGE-first ordering, so even though the v1 graph path (node_rag -> v1 retrieve ->
   build_index -> onnxruntime) has NO local BGE guard, BGE is already loaded by the time any request
   runs. This file therefore never touches onnx ordering itself — it relies on the lifespan contract.

7. Graph selection mirrors app.py init_graph() EXACTLY so HTTP and direct modes are equivalent:
   UI_GRAPH=v2 + AGENTIC_RAG=adaptive -> adaptive HITL graph; UI_GRAPH=v2 -> v2 linear HITL;
   else v1 build_graph_hitl. recursion_limit: adaptive -> adaptive_recursion_limit(); else 25.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any

from langgraph.types import Command

logger = logging.getLogger("backend.agent")


# ---------------------------------------------------------------------------
# Graph selection — MUST mirror app.py init_graph / _recursion_limit exactly.
# (Kept here as a function so both the lifespan and tests build the same graph.)
# ---------------------------------------------------------------------------


def build_graph_for_ui() -> tuple[Any, int]:
    """Build the HITL graph selected by the v2 config switches, return (compiled_graph, recursion_limit).

    Centralizes the UI_GRAPH + AGENTIC_RAG switch logic that app.py init_graph / _recursion_limit
    duplicate; the HTTP backend must select identically so a client sees the same behavior whether
    it talks to the backend or runs the graph in-process.
    """
    from src.v2 import config as v2cfg
    v2cfg.reload()

    if v2cfg.UI_GRAPH == "v2":
        from src.v2 import engage_v2
        engage_v2()
        if str(v2cfg.AGENTIC_RAG).lower() == "adaptive":
            from src.v2.agentic.adaptive import (build_graph_v2_adaptive_hitl,
                                                 adaptive_recursion_limit)
            return build_graph_v2_adaptive_hitl(), adaptive_recursion_limit()
        from src.v2.graph import build_graph_v2_hitl
        return build_graph_v2_hitl(), 25

    # default = v1 (frozen src/workflow.py)
    from src.workflow import build_graph_hitl
    return build_graph_hitl(), 25


# ---------------------------------------------------------------------------
# State extraction helpers — translate the LangGraph snapshot into the pydantic
# response models. One place to format, so every endpoint renders state identically.
# ---------------------------------------------------------------------------


def _state_fields(values: dict[str, Any]) -> dict[str, Any]:
    """Pull the common fields a frontend needs out of a LangGraph state-values dict.

    Every value uses .get() because the graph may stop early (injection-block / low-confidence
    short-circuit jumps to human_approval before generate/translate/risk ran), so draft/risk/
    draft_ja may be absent. The frontend already codes defensively this way (see app.py result block).
    """
    risk = values.get("risk", {}) or {}
    language = values.get("language", {}) or {}
    classification = values.get("classification", {}) or {}
    rag_context = values.get("rag_context", []) or []
    rag_hits = [
        {"content": h.get("content", ""), "source": h.get("source", ""),
         "similarity": float(h.get("similarity", 0.0))}
        for h in rag_context
    ]
    return {
        "language": {
            "language": language.get("language"),
            "confidence": language.get("confidence"),
            "degraded": bool(language.get("degraded", False)),
        },
        "classification": {
            "category": classification.get("category"),
            "confidence": classification.get("confidence"),
            "reason": classification.get("reason"),
            "degraded": bool(classification.get("degraded", False)),
        },
        "risk": {
            "level": risk.get("level"),
            "reasons": list(risk.get("reasons", []) or []),
            "blocker": bool(risk.get("blocker", False)),
            "confidence": risk.get("confidence"),
        },
        "rag_context": rag_hits,
        "rag_sufficient": bool(values.get("rag_sufficient", True)),
        "draft": values.get("draft", "") or "",
        "draft_ja": values.get("draft_ja", "") or "",
        "email_ja": values.get("email_ja", "") or "",
        "high_risk_lock": bool(risk.get("blocker", False)),
        "injection_blocked": bool(values.get("injection_blocked", False)),
        "recommended_questions": values.get("recommended_questions"),
        "degraded": bool(values.get("degraded", False)),
        "timeline": list(values.get("timeline", []) or []),
    }


def _is_paused_at_human_approval(snapshot) -> bool:
    """True iff the run is currently suspended at the human_approval interrupt.

    LangGraph exposes the set of nodes scheduled to run next as snapshot.next (a tuple of node
    names). When interrupt() fires inside node_human_approval, "human_approval" is pending in
    snapshot.next. This is exactly the test app.py:331 uses ("human_approval" in snapshot.next).
    """
    nxt = getattr(snapshot, "next", ()) or ()
    return "human_approval" in nxt


# ---------------------------------------------------------------------------
# AgentBackend
# ---------------------------------------------------------------------------


class AgentBackend:
    """Holds the compiled HITL graph + recursion_limit; exposes the REST-oriented operations.

    Instantiated once at FastAPI lifespan startup and stored on app.state (a single shared
    instance for the whole process — correct because the graph and its SqliteSaver are thread-safe
    under a single worker).
    """

    def __init__(self) -> None:
        self.graph, self.recursion_limit = build_graph_for_ui()
        logger.info("AgentBackend ready (recursion_limit=%d)", self.recursion_limit)

    # -- internal --------------------------------------------------------

    @staticmethod
    def _new_task_id() -> str:
        # Server-generated, globally unique. uuid4 is the right choice: it is the task id AND the
        # LangGraph thread_id, so uniqueness across browser sessions / server restarts is mandatory
        # (a collision would resume a STALE checkpoint — the exact bug app.py's _SESSION_EPOCH avoids).
        return uuid.uuid4().hex

    def _cfg(self, task_id: str) -> dict:
        return {"configurable": {"thread_id": task_id},
                "recursion_limit": self.recursion_limit}

    def _snapshot_values(self, task_id: str) -> tuple[dict[str, Any], Any]:
        """Return (values, snapshot) for a task_id. values={} if the thread has no checkpoint yet."""
        cfg = self._cfg(task_id)
        snapshot = self.graph.get_state(cfg)
        return (snapshot.values or {}), snapshot

    # -- POST /api/classify ---------------------------------------------

    def classify(self, email_text: str) -> dict[str, Any]:
        """Run only language + classify nodes. Cheaper than a full graph run for a pre-flight UI hint.

        Implementation note: these are pure functions of the provider; calling the nodes directly
        avoids spinning up the whole graph (no checkpoint, no retrieval) for a 2-node lookup. The
        nodes read state["__provider__"] if injected, else fall back to the default provider — same
        path the full graph uses.
        """
        from src.llm_provider import get_provider
        from src.workflow import node_classify, node_language
        provider = get_provider()
        st: dict[str, Any] = {"email_text": email_text, "__provider__": provider, "timeline": []}
        lang_out = node_language(st)
        cls_out = node_classify(st)
        return {
            "language": {
                "language": lang_out.get("language", {}).get("language"),
                "confidence": lang_out.get("language", {}).get("confidence"),
                "degraded": bool(lang_out.get("degraded", False)),
            },
            "classification": {
                "category": cls_out.get("classification", {}).get("category"),
                "confidence": cls_out.get("classification", {}).get("confidence"),
                "reason": cls_out.get("classification", {}).get("reason"),
                "degraded": bool(cls_out.get("degraded", False)),
            },
        }

    # -- POST /api/retrieve ---------------------------------------------

    def retrieve(self, query: str, category: str = "", top_k: int | None = None) -> dict[str, Any]:
        """v2 hybrid retrieval (vector leg + BM25 leg + fusion + BGE rerank). Reports which reranker ran.

        Uses retrieve_v2 (the v2 path) so the RAG_FUSION=rrf / RAG_RERANKER=bge shipped defaults
        apply — identical to what the v2 graph's node_retrieve_v2 does. The reranker label tells the
        client whether real BGE reranking happened or it degraded to passthrough (offline / no model).
        """
        from src.v2.rag.retrieve import retrieve_v2
        from src.v2.rag.reranker import get_reranker
        from src.v2 import config as v2cfg
        v2cfg.reload()

        hits = retrieve_v2(query, category=category, top_k=top_k)
        # Report the EFFECTIVE reranker (get_reranker already resolved availability -> passthrough).
        rr = get_reranker()
        reranker_name = "bge" if (rr is not None and getattr(rr, "available", False)) \
            else "passthrough"
        if (v2cfg.RAG_RERANKER or "").strip().lower() == "off":
            reranker_name = "off"
        # "degraded" here = no vector leg (BM25-only), which retrieve_v2 signals by having embedded
        # nothing. We cannot cheaply tell from the hits alone, so report the configured reranker state;
        # a more precise BM25-only flag would require exposing retrieve_v2 internals (out of scope).
        return {
            "hits": [{"content": h.get("content", ""), "source": h.get("source", ""),
                      "similarity": float(h.get("similarity", 0.0))} for h in hits],
            "reranker": reranker_name,
            "degraded": reranker_name == "passthrough" and
                        (v2cfg.RAG_RERANKER or "").strip().lower() == "bge",
        }

    # -- POST /api/generate ---------------------------------------------

    def generate(self, email_text: str) -> dict[str, Any]:
        """Full pipeline WITHOUT HITL pause (auto-approve). Returns draft + translations + risk.

        Runs the AUTO-APPROVE graph (no checkpointer; node_auto_approve passes straight to END),
        which is build_graph() / build_graph_v2() — a separate compiled graph from the HITL one.
        Sharing a process with the HITL graph is safe: the auto-approve graph has NO checkpointer, so
        it writes nothing to checkpoints.sqlite and cannot cross-contaminate HITL threads.
        """
        from src.v2 import config as v2cfg
        v2cfg.reload()
        adaptive = str(v2cfg.AGENTIC_RAG).lower() == "adaptive"
        if v2cfg.UI_GRAPH == "v2":
            if adaptive:
                from src.v2.agentic.adaptive import build_graph_v2_adaptive, adaptive_recursion_limit
                g = build_graph_v2_adaptive()
                rlim = adaptive_recursion_limit()
            else:
                from src.v2.graph import build_graph_v2
                g = build_graph_v2()
                rlim = 25
        else:
            from src.workflow import build_graph
            g = build_graph()
            rlim = 25
        # engage_v2 is needed for the v2 path (middleware rebinding of v1 nodes). For v1 build_graph
        # it is a no-op-relevant import only when UI_GRAPH=v2; guard it to the v2 branch to avoid
        # touching v1 behavior.
        if v2cfg.UI_GRAPH == "v2":
            from src.v2 import engage_v2
            engage_v2()
        state = g.invoke({"email_text": email_text, "email_id": "", "timeline": [],
                          "degraded": False},
                         config={"recursion_limit": rlim})
        return _state_fields(state)

    # -- POST /api/review (start) ---------------------------------------

    def start_review(self, email_text: str, email_id: str = "") -> dict[str, Any]:
        """Start a full HITL run. Returns task_id + status (paused at approval, or done if short-circuited).

        graph.invoke() returns at the interrupt() boundary (verified: app.py:325-331 relies on it),
        so a single sync call is enough — no streaming needed.
        """
        task_id = self._new_task_id()
        cfg = self._cfg(task_id)
        self.graph.invoke(
            {"email_text": email_text, "email_id": email_id, "timeline": [], "degraded": False},
            config=cfg,
        )
        snapshot = self.graph.get_state(cfg)
        paused = _is_paused_at_human_approval(snapshot)
        out = _state_fields(snapshot.values or {})
        out["task_id"] = task_id
        out["status"] = "paused" if paused else "done"
        return out

    # -- GET /api/review/{task_id} --------------------------------------

    def get_review(self, task_id: str) -> dict[str, Any]:
        """Poll a task's current state. status: paused | done | unknown (no checkpoint for that id)."""
        values, snapshot = self._snapshot_values(task_id)
        # An empty values dict + empty snapshot.next means no checkpoint exists for this thread_id
        # (either never started, or pruned). Report "unknown" so the client can 404.
        if not values and not getattr(snapshot, "next", ()):
            return {"task_id": task_id, "status": "unknown"}
        out = _state_fields(values)
        out["task_id"] = task_id
        out["status"] = "paused" if _is_paused_at_human_approval(snapshot) else "done"
        out["human_decision"] = values.get("human_decision")
        out["final_reply"] = values.get("final_reply")
        return out

    # -- POST /api/review/{task_id}/resume ------------------------------

    def resume_review(self, task_id: str, decision: str, edited_draft: str = "") -> dict[str, Any]:
        """Resume a paused task with a human decision. IDEMPOTENT: an already-done task is returned as-is.

        node_human_approval (src/workflow.py:182) reads the resumed dict as {decision, edited_draft}
        via interrupt()'s return value, then writes human_decision + final_reply. Invoking with
        Command(resume=...) drives exactly that contract.
        """
        values, snapshot = self._snapshot_values(task_id)
        # Idempotency guard: if this thread is no longer paused at human_approval, do NOT re-invoke
        # (a second resume would re-run node_human_approval's post-interrupt body on an already-
        # advanced graph; safer to just echo current state). An unknown task -> let the caller 404.
        if not values and not getattr(snapshot, "next", ()):
            return {"task_id": task_id, "status": "unknown"}
        if not _is_paused_at_human_approval(snapshot):
            # Already past the interrupt; return current state without re-running.
            out = _state_fields(values)
            out["task_id"] = task_id
            out["status"] = "done"
            out["human_decision"] = values.get("human_decision")
            out["final_reply"] = values.get("final_reply")
            return out

        cfg = self._cfg(task_id)
        resume_value = {"decision": decision, "edited_draft": edited_draft}
        self.graph.invoke(Command(resume=resume_value), config=cfg)
        snapshot = self.graph.get_state(cfg)
        values = snapshot.values or {}
        out = _state_fields(values)
        out["task_id"] = task_id
        out["status"] = "done"
        out["human_decision"] = values.get("human_decision")
        out["final_reply"] = values.get("final_reply")
        return out
