"""A7 CRM tool client: real MCP (mcp 1.28.0) + offline stub fallback + tool-result PII masking (implicit contract).

Backend selection:
- CRM_MCP_URL configured -> real MCP (streamable_http, async). The mcp SDK is async, so the real
  path lives in lookup_tenant_async(); callers must use it within an async context.
- Not configured / unreachable / offline -> StubCRM (reads JSON, sync, always available).

Implicit contract (core of this layer, see tools/__init__.py docstring): tenant PII returned by the
tool must pass through the SAME PII masking layer before being fed to the LLM. The v1 PII middleware
does not mask generate_draft's context (arg2) -- if tool results enter context verbatim they bypass
masking. Therefore as_context() masks in place at the tool layer using pii.py's RegexPIIDetector +
_mask_text, returning (masked_text, vault); unmask() restores with the same vault (outbound email
needs the real name). The contract is thus explicit: do not rely on downstream to remember masking --
mask at the tool exit.

Honesty boundary: when no CRM MCP service is available locally, lookup_tenant falls back to stub
(synthetic placeholder data); the real MCP path is genuine reachable code that takes effect only once
an MCP service exposing the lookup_tenant tool is deployed. The masking contract holds on both
backends (as_context is backend-agnostic).
"""
from __future__ import annotations

import asyncio
import logging
import os

from ...llm_provider import LLMResult  # noqa: F401  (keep type visibility symmetric with middleware)
from ..middleware.pii import RegexPIIDetector, _mask_text, _unmask_text
from .stub_crm import StubCRM

logger = logging.getLogger("v2.tools.mcp_client")


class CRMToolClient:
    """Tenant/contract info tool. Real MCP first, stub fallback; tool results are masked at the exit."""

    name = "crm"

    def __init__(self, stub: StubCRM | None = None):
        self._stub = stub or StubCRM()
        self._mcp_url = os.getenv("CRM_MCP_URL", "").strip()
        self._tried_mcp = False
        self._mcp_ok = False

    @property
    def backend(self) -> str:
        """Current effective backend: 'mcp' (configured and reachable) or 'stub'."""
        return "mcp" if (self._mcp_url and self._probe_mcp()) else "stub"

    def _probe_mcp(self) -> bool:
        """Lazily probe the real MCP (first call only). On failure records False and falls back to stub afterwards. The probe only checks importability + non-empty URL."""
        if self._tried_mcp:
            return self._mcp_ok
        self._tried_mcp = True
        if not self._mcp_url:
            return False
        try:
            import mcp  # noqa: F401
            self._mcp_ok = True
        except Exception as e:                  # noqa: BLE001
            logger.info("mcp SDK 不可用(%s),CRM 工具回 stub", type(e).__name__)
            self._mcp_ok = False
        return self._mcp_ok

    # ---- Sync entry (defaults to stub; real MCP needs async) ----

    def lookup_tenant(self, tenant_id: str) -> dict | None:
        """Look up tenant synchronously. No CRM_MCP_URL / probe failure -> stub.

        Real MCP is async (SDK constraint); the sync entry does not block on the network -- for real
        MCP data use lookup_tenant_async (inside an async graph / async caller).
        """
        if self._mcp_url and self._probe_mcp():
            logger.warning("真 MCP 后端需异步调用(lookup_tenant_async);本次同步回 stub。")
        return self._stub.lookup(tenant_id)

    async def lookup_tenant_async(self, tenant_id: str) -> dict | None:
        """Look up tenant asynchronously: real MCP (streamable_http); failure / no config -> stub.

        The real path requires an MCP service exposing a `lookup_tenant` tool with parameter {tenant_id}.
        """
        if not (self._mcp_url and self._probe_mcp()):
            return self._stub.lookup(tenant_id)
        try:
            from mcp import ClientSession
            from mcp.client.streamable_http import streamable_http_context

            async with streamable_http_context(self._mcp_url) as (read, write, _get_id):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.call_tool("lookup_tenant", {"tenant_id": tenant_id})
                    return _parse_tool_result(res)
        except Exception as e:                  # noqa: BLE001  network/service issue -> fallback
            logger.warning("MCP lookup_tenant 失败(%s: %s),回 stub", type(e).__name__, e)
            return self._stub.lookup(tenant_id)

    # ---- Implicit contract: mask tool results at exit ----

    def _format(self, record: dict) -> str:
        return "\n".join(f"{k}: {v}" for k, v in record.items())

    def as_context(self, record: dict | None) -> tuple[str, dict]:
        """Tool record -> MASKED context safe to feed the LLM + vault.

        Implicit contract: tenant PII (name/email/phone) is masked to tokens here using the same
        RegexPIIDetector from pii.py, ensuring tool data entering the LLM prompt has no plaintext PII.
        The vault is used by unmask for restoration (outbound email needs the real name).
        """
        if not record:
            return "", {"by_value": {}, "by_token": {}, "counter": {}}
        text = self._format(record)
        vault = {"by_value": {}, "by_token": {}, "counter": {}}
        masked = _mask_text(text, RegexPIIDetector(), vault)
        return masked, vault

    def unmask(self, text: str, vault: dict) -> str:
        """Restore tokens back to real values using the vault returned by as_context (used when assembling outbound email)."""
        return _unmask_text(text, vault)


def _parse_tool_result(result) -> dict | None:
    """Parse an MCP CallToolResult into a dict. Tolerant: field shapes vary slightly across SDK versions."""
    if result is None:
        return None
    # Common shape: result.content = [TextContent(text='<json>')]
    contents = getattr(result, "content", None) or []
    for c in contents:
        txt = getattr(c, "text", None)
        if txt:
            import json as _json
            try:
                return _json.loads(txt)
            except Exception:                   # noqa: BLE001
                return {"raw": txt}
    # May also be structuredContent
    sc = getattr(result, "structuredContent", None)
    if isinstance(sc, dict):
        return sc
    return None
