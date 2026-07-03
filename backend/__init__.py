"""FastAPI backend — REST API layer over the LangGraph workflow.

Architecture (commercial-grade front/back separation):
    Streamlit (frontend, HTTP client)
        |  HTTP (JSON over localhost)
        v
    FastAPI (backend, this package)
        |  invoke / get_state / Command(resume=)
        v
    LangGraph  ->  Adaptive Agentic RAG  ->  ChromaDB + BM25

This package REUSES the frozen src/ nodes and graphs (src/workflow.py, src/v2/graph.py,
src/v2/agentic/adaptive.py) — it does not reimplement pipeline logic. It exposes the LangGraph
workflow as a set of REST endpoints so the Streamlit UI (or any HTTP client) can drive it without
importing LangGraph itself.

Modules:
    app.py     — FastAPI instance + lifespan (BGE preload, one-time graph build, CORS, router mount)
    agent.py   — AgentBackend service layer (the graph wrapper; classify/retrieve/generate/review/resume)
    schemas.py — pydantic v2 request/response models for every endpoint
    routers.py — thin route handlers delegating to AgentBackend
    client.py  — client-side helper (AgentClient protocol + Http/Direct impls) used by app.py

Run:
    uvicorn backend.app:app --host 0.0.0.0 --port 8000 --workers 1
(see run_backend.bat / run_backend.sh). Single worker is REQUIRED because the LangGraph SqliteSaver
checkpointer is single-instance (DEPLOY.md §6.7); multi-worker needs a Postgres checkpointer.
"""
