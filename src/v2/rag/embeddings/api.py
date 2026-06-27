"""APIEmbedding: remote embedding API (OpenAI-compatible text-embedding endpoint).

Purpose: when you don't want to run BGE-M3 (2.3GB) locally, use a hosted embedding
API (e.g. text-embedding-3-small).
Fallback: no OPENAI_API_KEY -> available=False -> the registry falls back to v1.

Honesty boundary: a remote API sends knowledge-base text off-premises, so it must
follow the same governance as the PII redaction layer (this class does not redact on
its own; on real integration the caller should run PII masking first — see the implicit
contracts in A5/A7). For now this is a "if key present, it's usable" placeholder; a real
switch likewise requires A/B testing first.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("v2.rag.api")


class APIEmbedding:
    name = "api"

    def __init__(self):
        self._key = os.getenv("OPENAI_API_KEY", "")
        self._base = os.getenv("OPENAI_BASE_URL", "")    # DeepSeek-compatible endpoints, etc.
        self._model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        self._client = None
        self.available = False
        self.dim = 0
        if not self._key:
            logger.info("APIEmbedding 无 OPENAI_API_KEY → available=False(回 v1)")
            return
        try:
            from openai import OpenAI
            kw = {"api_key": self._key}
            if self._base:
                kw["base_url"] = self._base
            self._client = OpenAI(**kw)
            self.available = True                       # mark available once key+client exist; dim filled after first embed
        except Exception as e:                          # noqa: BLE001
            logger.info("APIEmbedding 初始化失败(%s)→ 回 v1", type(e).__name__)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.available or not texts:
            return []
        try:
            resp = self._client.embeddings.create(model=self._model, input=list(texts))
            rows = [[float(x) for x in d.embedding] for d in resp.data]
            if rows and not self.dim:
                self.dim = len(rows[0])
            return rows
        except Exception as e:                          # noqa: BLE001
            logger.warning("APIEmbedding.embed 失败(%s)", type(e).__name__)
            return []
