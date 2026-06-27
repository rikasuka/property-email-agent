"""P1-9:A7 MCP tools + implicit contract (tool-result-exit PII masking) tests.

Core invariant (implicit contract): tenant PII returned by a tool must pass through
the SAME PII masking layer before being fed to the LLM.
CRMToolClient.as_context() uses RegexPIIDetector + _mask_text from pii.py to mask
at the tool exit, so the contract holds explicitly — rather than relying on the
downstream generate_draft to remember masking context(arg2).

Other: stub CRM is queryable offline; no CRM_MCP_URL -> backend=stub; the async path
falls back to stub when no service is available.
"""
from __future__ import annotations

import asyncio
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2.tools import CRMToolClient, StubCRM


# ---------------- StubCRM ----------------

def test_stub_crm_lookup_returns_record():
    crm = StubCRM()
    rec = crm.lookup("T-1001")
    assert rec is not None
    assert rec["name"] == "田中様"
    assert rec["email"] == "tanaka@example.com"
    assert rec["unit"] == "302"


def test_stub_crm_lookup_missing_returns_none():
    assert StubCRM().lookup("DOES-NOT-EXIST") is None


def test_stub_crm_search_by_field():
    hits = StubCRM().search(unit="205")
    assert len(hits) == 1 and hits[0]["tenant_id"] == "T-1003"


# ---------------- CRMToolClient backend selection ----------------

def test_backend_is_stub_without_url(monkeypatch):
    monkeypatch.delenv("CRM_MCP_URL", raising=False)
    c = CRMToolClient()
    assert c.backend == "stub"                      # no URL -> stub


def test_lookup_tenant_uses_stub_sync(monkeypatch):
    monkeypatch.delenv("CRM_MCP_URL", raising=False)
    rec = CRMToolClient().lookup_tenant("T-1002")
    assert rec is not None and rec["name"] == "John Smith"


def test_lookup_tenant_async_falls_back_to_stub(monkeypatch):
    """Async path: without CRM_MCP_URL -> falls back to stub, does not crash."""
    monkeypatch.delenv("CRM_MCP_URL", raising=False)
    c = CRMToolClient()
    rec = asyncio.run(c.lookup_tenant_async("T-1001"))
    assert rec is not None and rec["tenant_id"] == "T-1001"


# ---------------- Implicit contract: tool-result-exit masking (core of this layer) ----------------

def test_as_context_masks_tenant_pii():
    """Implicit contract: as_context masks tenant name/email into tokens so plaintext never reaches the LLM."""
    c = CRMToolClient()
    rec = c.lookup_tenant("T-1001")
    masked, vault = c.as_context(rec)
    # Plaintext PII is absent
    assert "田中様" not in masked
    assert "tanaka@example.com" not in masked
    # Tokens present (same masking layer: RegexPIIDetector)
    assert "[PII_NAME_" in masked
    assert "[PII_EMAIL_" in masked
    # Non-sensitive fields retained (unit/balance are business data, not masked)
    assert "302" in masked and "paid" in masked
    # Vault non-empty (reversible)
    assert vault["by_token"]


def test_unmask_restores_original():
    """unmask is the exact inverse of as_context — restores the real name when assembling the outbound email."""
    c = CRMToolClient()
    rec = c.lookup_tenant("T-1001")
    masked, vault = c.as_context(rec)
    restored = c.unmask(masked, vault)
    original = c._format(rec)
    assert restored == original
    assert "田中様" in restored and "tanaka@example.com" in restored


def test_as_context_none_record_returns_empty():
    masked, vault = CRMToolClient().as_context(None)
    assert masked == ""
    assert vault["by_token"] == {}


def test_masking_reuses_same_detector_as_pii_middleware():
    """Contract core: the tool layer masks using the SAME RegexPIIDetector from pii.py (single masking source, not a reimplementation)."""
    import inspect
    from src.v2.tools import mcp_client
    from src.v2.middleware import pii as pii_mod
    src = inspect.getsource(mcp_client)
    assert "RegexPIIDetector" in src and "_mask_text" in src     # Reused, not rewritten
    # And indeed the same object (same class)
    assert mcp_client.RegexPIIDetector is pii_mod.RegexPIIDetector


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
