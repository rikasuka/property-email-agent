"""Pydantic v2 request/response models for the REST API.

These are intentionally thin: they mirror the LangGraph state channels the UI already consumes
(see app.py _state_from_cached / the result display), so a frontend can swap "direct graph" for
"HTTP" without reshaping data.

Design notes:
    - All fields are optional on response models where a node may not have run yet (e.g. on the
      low-confidence / injection-blocked short-circuit, draft/risk are absent). Optional = the UI's
      `.get()` pattern over JSON, never a KeyError.
    - timeline entries are intentionally loosely typed (dict[str, Any]): the workflow appends
      heterogeneous per-step records (language_detection / classification / rag_retrieval / ...).
      Tightening them to a sum type would couple the API to every node's output shape.
    - `confidence` floats are 0..1; the UI formats them with :.2f.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Shared sub-shapes (mirror the workflow node outputs)
# --------------------------------------------------------------------------- #


class LanguageOut(BaseModel):
    language: str | None = None
    confidence: float | None = None
    degraded: bool = False


class ClassificationOut(BaseModel):
    category: str | None = None
    confidence: float | None = None
    reason: str | None = None
    degraded: bool = False


class RiskOut(BaseModel):
    level: str | None = None
    reasons: list[str] = Field(default_factory=list)
    blocker: bool = False
    confidence: float | None = None


class RetrievalHit(BaseModel):
    content: str = ""
    source: str = ""
    similarity: float = 0.0


# --------------------------------------------------------------------------- #
# POST /api/classify
# --------------------------------------------------------------------------- #


class ClassifyRequest(BaseModel):
    email_text: str = Field(..., min_length=1, description="The tenant email body to classify.")


class ClassifyResponse(BaseModel):
    language: LanguageOut = Field(default_factory=LanguageOut)
    classification: ClassificationOut = Field(default_factory=ClassificationOut)


# --------------------------------------------------------------------------- #
# POST /api/retrieve
# --------------------------------------------------------------------------- #


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query (typically the email body).")
    category: str = Field("", description="Optional category to bias same-category hits.")
    top_k: int | None = Field(None, gt=0, description="Override the default top-k (v1 TOP_K=5).")


class RetrieveResponse(BaseModel):
    hits: list[RetrievalHit] = Field(default_factory=list)
    reranker: str = Field("unknown", description="Which reranker path ran (bge / v1 / passthrough).")
    degraded: bool = Field(False, description="True if retrieval fell back to BM25-only.")


# --------------------------------------------------------------------------- #
# POST /api/generate  (no HITL pause; auto-approve path returns the full draft+translations+risk)
# --------------------------------------------------------------------------- #


class GenerateRequest(BaseModel):
    email_text: str = Field(..., min_length=1)


class GenerateResponse(BaseModel):
    language: LanguageOut = Field(default_factory=LanguageOut)
    classification: ClassificationOut = Field(default_factory=ClassificationOut)
    rag_context: list[RetrievalHit] = Field(default_factory=list)
    rag_sufficient: bool = True
    draft: str = ""
    draft_ja: str = ""
    email_ja: str = ""
    risk: RiskOut = Field(default_factory=RiskOut)
    degraded: bool = False
    timeline: list[dict[str, Any]] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# POST /api/review  (full graph; pauses at human_approval interrupt)
# --------------------------------------------------------------------------- #


class ReviewStartRequest(BaseModel):
    email_text: str = Field(..., min_length=1)
    email_id: str = Field("", description="Optional client-side id (only for display; task_id is server-generated).")


class ReviewStartResponse(BaseModel):
    task_id: str = Field(..., description="Server-generated task id == LangGraph thread_id. Use in GET/POST below.")
    status: Literal["paused", "done"]
    # The state the UI needs to render the approval panel. On the paused case these are the
    # pre-interrupt node outputs (language/classification/draft/risk/timeline); on a no-HITL
    # short-circuit they may be sparse.
    language: LanguageOut = Field(default_factory=LanguageOut)
    classification: ClassificationOut = Field(default_factory=ClassificationOut)
    risk: RiskOut = Field(default_factory=RiskOut)
    draft: str = ""
    draft_ja: str = ""
    email_ja: str = ""
    rag_context: list[RetrievalHit] = Field(default_factory=list)
    rag_sufficient: bool = True
    high_risk_lock: bool = False
    injection_blocked: bool = False
    recommended_questions: list[str] | None = None
    degraded: bool = False
    timeline: list[dict[str, Any]] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# GET /api/review/{task_id}   +   POST /api/review/{task_id}/resume
# --------------------------------------------------------------------------- #


class ReviewStatusResponse(BaseModel):
    task_id: str
    status: Literal["paused", "done", "unknown"]
    human_decision: str | None = None
    final_reply: str | None = None
    # Always echo the full current state so a polling client can re-render uniformly.
    language: LanguageOut = Field(default_factory=LanguageOut)
    classification: ClassificationOut = Field(default_factory=ClassificationOut)
    risk: RiskOut = Field(default_factory=RiskOut)
    draft: str = ""
    draft_ja: str = ""
    email_ja: str = ""
    high_risk_lock: bool = False
    degraded: bool = False
    timeline: list[dict[str, Any]] = Field(default_factory=list)


class ResumeRequest(BaseModel):
    decision: Literal["approve", "edit", "reject"]
    edited_draft: str = Field("", description="Required only when decision == 'edit'.")


class ResumeResponse(ReviewStatusResponse):
    pass


# --------------------------------------------------------------------------- #
# GET /api/health
# --------------------------------------------------------------------------- #


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    provider_mode: Literal["deterministic", "openai"] = "deterministic"
    ui_graph: str = "v1"
    agentic_rag: str = "off"
    reranker: str = "bge"
    kb_doc_count: int = 0
    bge_available: bool = False
    # NOTE: no chroma_ready field here on purpose — reporting it would require initializing chromadb,
    # which initializes onnxruntime, which (on Windows) must NOT happen before the BGE preload in the
    # lifespan (DEPLOY.md §6.1). kb_doc_count is a pure filesystem count and is onnx-safe.
