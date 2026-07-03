"""Backend smoke tests: AgentBackend service layer + FastAPI TestClient end-to-end.

These do NOT start a real uvicorn server — they use FastAPI's TestClient (in-process) and call the
AgentBackend directly. That keeps them hermetic and fast, and lets us assert the HITL round-trip
(start -> paused -> resume -> done) without network plumbing.

Coverage:
  - /api/health returns config snapshot WITHOUT touching onnxruntime (kb_doc_count is a file count).
  - /api/review on a JA high-risk complaint email PAUSES at human_approval with high_risk_lock=True.
  - GET /api/review/{id} while paused reports status=paused.
  - POST /api/review/{id}/resume approve -> status=done, human_decision=approve, final_reply non-empty.
  - resume is IDEMPOTENT: a second resume returns status=done with the SAME final_reply (no re-run).
  - GET on an unknown task_id -> 404.
  - /api/classify and /api/retrieve return well-formed payloads.

Determinism: tests run in deterministic-stub mode (no DEEPSEEK/OPENAI key in CI), so classify/risk
hit the rule path. That is the intended main path (DEPLOY.md §0), not a degraded fallback.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure the project root is importable (matches pytest rootdir behavior).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# Force the deterministic stub so the test is hermetic regardless of the host's .env.
os.environ.setdefault("FORCE_DETERMINISTIC", "1")

import pytest

# A JA high-risk complaint (mirrors the cached demo-ja-complaint-high body): contains 補償/減免/解約
# BLOCKER keywords -> the rule risk layer must flag blocker=True -> the graph pauses for HITL.
JA_HIGH_RISK = (
    "管理会社ご担当者様\n\n"
    "上の階の騒音が全く改善されません。今月の家賃の減免と、精神的苦痛に対する補償を強く求めます。"
    "もし誠意ある対応がなければ、契約の解除も含めて法的手段を検討します。\n\n"
    "〇〇号室 入居者"
)

# A low-risk ZH repair email: no BLOCKER keywords -> risk Low -> still pauses (every reply requires
# HITL) but high_risk_lock=False.
ZH_LOW_RISK = "您好,我是3栋502室的租户。厨房水龙头漏水,地板湿了,麻烦尽快安排维修。"


@pytest.fixture(scope="module")
def backend():
    """Build one AgentBackend for the whole module (graph build is the expensive part)."""
    from backend.agent import AgentBackend
    return AgentBackend()


# --------------------------------------------------------------------------- #
# AgentBackend (service layer, no HTTP)
# --------------------------------------------------------------------------- #


def test_classify_returns_language_and_category(backend):
    out = backend.classify(ZH_LOW_RISK)
    assert out["language"]["language"] in {"zh", "en", "ja", "ko", "unknown"}
    assert out["classification"]["category"]


def test_retrieve_returns_hits(backend):
    out = backend.retrieve("厨房漏水维修", category="Repair", top_k=3)
    assert isinstance(out["hits"], list)
    # Reranker label is one of the documented values.
    assert out["reranker"] in {"bge", "v1", "off", "passthrough"}


def test_review_high_risk_pauses(backend):
    out = backend.start_review(JA_HIGH_RISK, email_id="smoke-ja")
    assert out["status"] == "paused"
    assert out["high_risk_lock"] is True
    assert out["task_id"]


def test_review_poll_and_resume_idempotent(backend):
    started = backend.start_review(JA_HIGH_RISK, email_id="smoke-resume")
    task_id = started["task_id"]
    assert started["status"] == "paused"

    # Poll while paused.
    polled = backend.get_review(task_id)
    assert polled["status"] == "paused"
    assert polled["high_risk_lock"] is True

    # Resume approve -> done.
    resumed = backend.resume_review(task_id, decision="approve")
    assert resumed["status"] == "done"
    assert resumed["human_decision"] == "approve"
    assert resumed["final_reply"]  # non-empty: the draft is sent on approve
    first_final = resumed["final_reply"]

    # Idempotency: a second resume must NOT re-run or change the result.
    resumed2 = backend.resume_review(task_id, decision="reject")
    assert resumed2["status"] == "done"
    assert resumed2["final_reply"] == first_final


def test_review_unknown_task_is_unknown(backend):
    out = backend.get_review("does-not-exist-12345")
    assert out["status"] == "unknown"


def test_review_low_risk_pauses_without_lock(backend):
    out = backend.start_review(ZH_LOW_RISK, email_id="smoke-zh")
    assert out["status"] == "paused"
    assert out["high_risk_lock"] is False


# --------------------------------------------------------------------------- #
# FastAPI TestClient (HTTP layer end-to-end, in-process)
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def client():
    # Importing backend.app triggers the lifespan, which preloads BGE + builds the graph ONCE.
    # Use a fresh app instance so the lifespan runs under our test env.
    from fastapi.testclient import TestClient
    from backend.app import create_app
    with TestClient(create_app()) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["provider_mode"] in {"deterministic", "openai"}
    assert isinstance(body["kb_doc_count"], int) and body["kb_doc_count"] >= 0


def test_http_review_roundtrip(client):
    # Start
    r = client.post("/api/review", json={"email_text": JA_HIGH_RISK, "email_id": "http-ja"})
    assert r.status_code == 200, r.text
    started = r.json()
    assert started["status"] == "paused"
    assert started["high_risk_lock"] is True
    task_id = started["task_id"]

    # Poll
    r = client.get(f"/api/review/{task_id}")
    assert r.status_code == 200
    assert r.json()["status"] == "paused"

    # Resume approve
    r = client.post(f"/api/review/{task_id}/resume", json={"decision": "approve"})
    assert r.status_code == 200, r.text
    resumed = r.json()
    assert resumed["status"] == "done"
    assert resumed["human_decision"] == "approve"
    assert resumed["final_reply"]

    # Double-resume idempotent (200, unchanged)
    r2 = client.post(f"/api/review/{task_id}/resume", json={"decision": "reject"})
    assert r2.status_code == 200
    assert r2.json()["final_reply"] == resumed["final_reply"]


def test_http_unknown_task_404(client):
    r = client.get("/api/review/no-such-task-999")
    assert r.status_code == 404


def test_http_resume_unknown_task_404(client):
    r = client.post("/api/review/no-such-task-999/resume", json={"decision": "approve"})
    assert r.status_code == 404


def test_http_edit_requires_draft(client):
    r = client.post("/api/review", json={"email_text": JA_HIGH_RISK})
    task_id = r.json()["task_id"]
    r = client.post(f"/api/review/{task_id}/resume",
                    json={"decision": "edit", "edited_draft": ""})
    assert r.status_code == 400


def test_http_classify_and_retrieve(client):
    r = client.post("/api/classify", json={"email_text": ZH_LOW_RISK})
    assert r.status_code == 200
    assert r.json()["classification"]["category"]

    r = client.post("/api/retrieve", json={"query": "漏水维修", "category": "Repair"})
    assert r.status_code == 200
    assert isinstance(r.json()["hits"], list)
