"""A7 tool channel: MCP client + offline stub CRM.

Addresses a v1 pain point: tenant/contract/balance information could only be
hard-guessed inside the FAQ via RAG — there was no real data source. A7 connects
MCP tools (mcp 1.28.0 installed, can connect to the service pointed at by
CRM_MCP_URL) to fetch real tenant data; with no service / offline it falls back
to the stub CRM (reads JSON), keeping everything green for demos.

Implicit contract (core of this layer): tenant PII (name/email/phone) returned
by tools MUST pass through the same PII masking layer before being fed to the
LLM. Because the v1 PII middleware only masks email_text/draft and does NOT mask
the context (arg2, the RAG channel) of generate_draft — if tool results entered
context as-is they would bypass masking and leak PII. Therefore
CRMToolClient.as_context() applies the same RegexPIIDetector + _mask_text from
pii.py to mask at the tool layer, making the contract explicit (not relying on
whether downstream remembers to mask).
"""
from .mcp_client import CRMToolClient
from .stub_crm import StubCRM

__all__ = ["CRMToolClient", "StubCRM"]
