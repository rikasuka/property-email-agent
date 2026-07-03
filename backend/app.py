"""FastAPI application factory + lifespan.

Lifespan contract (the load-bearing part of this whole package):

    The BGE/onnxruntime DLL deadlock (DEPLOY.md §6.1) is a CROSS-REQUEST hazard in a long-lived
    backend. The rule is "BGE must load BEFORE onnxruntime initializes". retrieve_v2 enforces that
    ordering ONLY within its own body (src/v2/rag/retrieve.py:_preload_bge_if_enabled); the v1 graph
    path (node_rag -> v1 retrieve -> build_index -> chromadb.PersistentClient -> onnxruntime) has NO
    such guard. So if request A runs the v1 graph (onnxruntime up) and request B then runs the v2
    retrieve path, BGE loads AFTER onnxruntime -> deadlock.

    The fix lives HERE, at process start: if RAG_RERANKER=bge, preload BGE in the lifespan BEFORE
    building the graph and BEFORE serving any request. That establishes a process-wide BGE-first
    ordering, so EVERY subsequent request order is safe regardless of which path it takes. It is a
    no-op when RAG_RERANKER != bge (v1/off), so non-BGE deployments pay nothing.

After preload, the graph is built ONCE and cached on app.state.backend (a single AgentBackend).
SqliteSaver is thread-safe under a single worker (see agent.py header), so one instance serves all
requests via uvicorn --workers 1.
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .agent import AgentBackend

logger = logging.getLogger("backend")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")


# ---------------------------------------------------------------------------
# kb_doc_count WITHOUT initializing onnxruntime (DEPLOY.md §6.1 — chromadb init
# pulls in onnxruntime, which must not happen before the BGE preload in the lifespan).
# This is a pure filesystem count over the seed jsonl files.
# ---------------------------------------------------------------------------


def _count_kb_docs_on_disk() -> int:
    """Count knowledge records in data/{faq,cases,templates}/*.jsonl without touching chromadb.

    Mirrors the corpus build_index() globs (src/rag.py:75). Returns the record count (not file
    count) so the number matches what retrieve() would see. Safe at any time — no onnx, no network.
    """
    data_dir = Path(__file__).resolve().parent.parent / "data"
    n = 0
    for sub in ("faq", "cases", "templates"):
        for jf in (data_dir / sub).glob("*.jsonl"):
            try:
                for line in jf.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        n += 1
            except OSError:
                continue
    return n


def _preload_bge() -> bool:
    """Preload the BGE reranker BEFORE anything can initialize onnxruntime. Returns BGE availability.

    This is the cross-request-deadlock fix: by loading BGE first at process start, any later
    request (v1 graph's build_index, or v2 retrieve) finds BGE already up, so the §6.1 ordering
    invariant holds process-wide. No-op when RAG_RERANKER != bge.
    """
    try:
        from src.v2 import config as v2cfg
        v2cfg.reload()
        if (v2cfg.RAG_RERANKER or "").strip().lower() != "bge":
            return False
        from src.v2.rag.retrieve import _preload_bge_if_enabled
        _preload_bge_if_enabled()
        from src.v2.rag.reranker import get_reranker
        rr = get_reranker()
        return bool(getattr(rr, "available", False))
    except Exception as exc:  # noqa: BLE001 — preload must never block backend startup
        logger.warning("BGE preload skipped (%s); retrieve will passthrough-rerank.", exc)
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. BGE FIRST (before any onnxruntime init). See module docstring.
    bge_available = _preload_bge()
    logger.info("BGE preload: available=%s", bge_available)

    # 2. Build the graph ONCE (and the SqliteSaver). build_graph_for_ui() compiles without invoking
    #    nodes, so it does not touch onnxruntime; onnx init still happens lazily on first retrieve,
    #    which is now safe because BGE is already loaded.
    backend = AgentBackend()
    app.state.backend = backend
    app.state.bge_available = bge_available
    app.state.kb_doc_count = _count_kb_docs_on_disk()

    # Snapshot the provider mode + config flags for /api/health (read once, not per-request).
    from src.llm_provider import get_provider
    from src.v2 import config as v2cfg
    v2cfg.reload()
    provider = get_provider()
    app.state.provider_mode = getattr(provider, "name", "deterministic")
    app.state.ui_graph = v2cfg.UI_GRAPH
    app.state.agentic_rag = str(v2cfg.AGENTIC_RAG)
    app.state.reranker = v2cfg.RAG_RERANKER

    logger.info("Backend up: provider=%s ui_graph=%s agentic=%s reranker=%s kb_docs=%d",
                app.state.provider_mode, app.state.ui_graph, app.state.agentic_rag,
                app.state.reranker, app.state.kb_doc_count)
    yield
    # No explicit teardown needed: the SqliteSaver connection lives for the process lifetime;
    # uvicorn owns the process and closes it on shutdown.


def create_app() -> FastAPI:
    app = FastAPI(
        title="property-email-agent backend",
        description="REST API over the multilingual (JA/ZH/EN/KO) property-email LangGraph workflow. "
                    "Streamlit (or any HTTP client) -> FastAPI -> LangGraph -> Adaptive Agentic RAG.",
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS: the Streamlit frontend runs on a different origin (:8501) than this backend (:8000).
    # For a localhost demo this is permissive; tighten allow_origins for a real deployment.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    from .routers import router
    app.include_router(router, prefix="/api")
    return app


app = create_app()
