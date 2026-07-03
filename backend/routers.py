"""REST route handlers — thin delegations to AgentBackend.

Each handler is a sync `def` (not `async def`) ON PURPOSE: graph.invoke() is a blocking call
(LLM round-trips, BM25, optional BGE rerank) that can take seconds to tens of seconds. FastAPI runs
sync endpoints in the Starlette AnyIO threadpool, so a blocking call does NOT stall the event loop
— other requests keep flowing. Making these `async def` with a blocking invoke() inside WOULD block
the loop and serialize all requests. (See ARCHITECTURE.md for the sync-vs-async rationale.)

Error handling philosophy: the workflow is built to degrade, not throw — the deterministic-stub
provider path never raises on a missing key, and retrieve falls back to BM25-only on chromadb
errors. So the common path returns 200 with a `degraded` flag rather than 5xx. We still catch the
unexpected and surface a 500 with the message so a client never gets a raw traceback.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

from . import schemas

logger = logging.getLogger("backend.routers")
router = APIRouter()


def _backend(request: Request) -> "object":
    """Pull the shared AgentBackend off app.state (set in the lifespan)."""
    backend = getattr(request.app.state, "backend", None)
    if backend is None:  # pragma: no cover — lifespan always sets it before requests arrive
        raise HTTPException(status_code=503, detail="backend not initialized")
    return backend


# --------------------------------------------------------------------------- #
# GET /api/health
# --------------------------------------------------------------------------- #


@router.get("/health", response_model=schemas.HealthResponse)
def health(request: Request) -> schemas.HealthResponse:
    """Liveness + config snapshot. Pure metadata — does NOT invoke the graph or touch onnxruntime."""
    s = request.app.state
    return schemas.HealthResponse(
        provider_mode=s.provider_mode,
        ui_graph=s.ui_graph,
        agentic_rag=s.agentic_rag,
        reranker=s.reranker,
        kb_doc_count=s.kb_doc_count,
        bge_available=bool(getattr(s, "bge_available", False)),
    )


# --------------------------------------------------------------------------- #
# POST /api/classify
# --------------------------------------------------------------------------- #


@router.post("/classify", response_model=schemas.ClassifyResponse)
def classify(body: schemas.ClassifyRequest, request: Request) -> schemas.ClassifyResponse:
    """Language detection + category classification (no retrieval, no generation)."""
    try:
        out = _backend(request).classify(body.email_text)
    except Exception as exc:  # noqa: BLE001
        logger.exception("classify failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return schemas.ClassifyResponse(
        language=schemas.LanguageOut(**out["language"]),
        classification=schemas.ClassificationOut(**out["classification"]),
    )


# --------------------------------------------------------------------------- #
# POST /api/retrieve
# --------------------------------------------------------------------------- #


@router.post("/retrieve", response_model=schemas.RetrieveResponse)
def retrieve(body: schemas.RetrieveRequest, request: Request) -> schemas.RetrieveResponse:
    """v2 hybrid retrieval (vector + BM25 + fusion + BGE rerank)."""
    try:
        out = _backend(request).retrieve(body.query, category=body.category, top_k=body.top_k)
    except Exception as exc:  # noqa: BLE001
        logger.exception("retrieve failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return schemas.RetrieveResponse(
        hits=[schemas.RetrievalHit(**h) for h in out["hits"]],
        reranker=out["reranker"],
        degraded=out["degraded"],
    )


# --------------------------------------------------------------------------- #
# POST /api/generate  (auto-approve, no HITL)
# --------------------------------------------------------------------------- #


@router.post("/generate", response_model=schemas.GenerateResponse)
def generate(body: schemas.GenerateRequest, request: Request) -> schemas.GenerateResponse:
    """Full pipeline with auto-approve (no human pause). Returns draft + translations + risk."""
    try:
        out = _backend(request).generate(body.email_text)
    except Exception as exc:  # noqa: BLE001
        logger.exception("generate failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return schemas.GenerateResponse(
        language=schemas.LanguageOut(**out["language"]),
        classification=schemas.ClassificationOut(**out["classification"]),
        rag_context=[schemas.RetrievalHit(**h) for h in out["rag_context"]],
        rag_sufficient=out["rag_sufficient"],
        draft=out["draft"],
        draft_ja=out["draft_ja"],
        email_ja=out["email_ja"],
        risk=schemas.RiskOut(**out["risk"]),
        degraded=out["degraded"],
        timeline=out["timeline"],
    )


# --------------------------------------------------------------------------- #
# POST /api/review  (start a HITL run)
# --------------------------------------------------------------------------- #


@router.post("/review", response_model=schemas.ReviewStartResponse)
def start_review(body: schemas.ReviewStartRequest,
                 request: Request) -> schemas.ReviewStartResponse:
    """Start a full HITL run; returns task_id + status (paused at approval, or done)."""
    try:
        out = _backend(request).start_review(body.email_text, email_id=body.email_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("start_review failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if out.get("status") == "unknown":
        raise HTTPException(status_code=500, detail="review did not produce a task state")
    return schemas.ReviewStartResponse(
        task_id=out["task_id"],
        status=out["status"],
        language=schemas.LanguageOut(**out["language"]),
        classification=schemas.ClassificationOut(**out["classification"]),
        risk=schemas.RiskOut(**out["risk"]),
        draft=out["draft"],
        draft_ja=out["draft_ja"],
        email_ja=out["email_ja"],
        rag_context=[schemas.RetrievalHit(**h) for h in out["rag_context"]],
        rag_sufficient=out["rag_sufficient"],
        high_risk_lock=out["high_risk_lock"],
        injection_blocked=out["injection_blocked"],
        recommended_questions=out["recommended_questions"],
        degraded=out["degraded"],
        timeline=out["timeline"],
    )


# --------------------------------------------------------------------------- #
# GET /api/review/{task_id}   (poll)
# --------------------------------------------------------------------------- #


@router.get("/review/{task_id}", response_model=schemas.ReviewStatusResponse)
def get_review(task_id: str, request: Request) -> schemas.ReviewStatusResponse:
    """Poll a task's state. 404 if the task_id has no checkpoint (unknown / never started)."""
    out = _backend(request).get_review(task_id)
    if out.get("status") == "unknown":
        raise HTTPException(status_code=404, detail=f"unknown task_id: {task_id}")
    return schemas.ReviewStatusResponse(
        task_id=out["task_id"],
        status=out["status"],
        human_decision=out.get("human_decision"),
        final_reply=out.get("final_reply"),
        language=schemas.LanguageOut(**out["language"]),
        classification=schemas.ClassificationOut(**out["classification"]),
        risk=schemas.RiskOut(**out["risk"]),
        draft=out["draft"],
        draft_ja=out["draft_ja"],
        email_ja=out["email_ja"],
        high_risk_lock=out["high_risk_lock"],
        degraded=out["degraded"],
        timeline=out["timeline"],
    )


# --------------------------------------------------------------------------- #
# POST /api/review/{task_id}/resume
# --------------------------------------------------------------------------- #


@router.post("/review/{task_id}/resume", response_model=schemas.ResumeResponse)
def resume_review(task_id: str, body: schemas.ResumeRequest,
                  request: Request) -> schemas.ResumeResponse:
    """Resume a paused task with approve/edit/reject. Idempotent on an already-done task."""
    if body.decision == "edit" and not body.edited_draft.strip():
        raise HTTPException(status_code=400, detail="edited_draft is required when decision=edit")
    out = _backend(request).resume_review(task_id, body.decision, body.edited_draft)
    if out.get("status") == "unknown":
        raise HTTPException(status_code=404, detail=f"unknown task_id: {task_id}")
    return schemas.ResumeResponse(
        task_id=out["task_id"],
        status=out["status"],
        human_decision=out.get("human_decision"),
        final_reply=out.get("final_reply"),
        language=schemas.LanguageOut(**out["language"]),
        classification=schemas.ClassificationOut(**out["classification"]),
        risk=schemas.RiskOut(**out["risk"]),
        draft=out["draft"],
        draft_ja=out["draft_ja"],
        email_ja=out["email_ja"],
        high_risk_lock=out["high_risk_lock"],
        degraded=out["degraded"],
        timeline=out["timeline"],
    )
