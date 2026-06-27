"""V1ChromaEmbedding: wraps the v1 Chroma default embedding (ONNX all-MiniLM-L6-v2).

This is the embedding actually used by v1 (invoked internally via coll.query); here it is
[extracted as an independent unit] for unified registry governance. The v1 rag source is left
untouched; this class references the same DefaultEmbeddingFunction — a single source of truth.

Honest boundary: ONNX all-MiniLM-L6-v2 is an [English-centric] model (v1 itself admits it is
not truly multilingual). Chinese/Japanese/Korean recall relies primarily on BM25 character-level
tokenization as a fallback, with vectors only supplementing semantic neighbors. This is exactly
the structural shortfall that A1 (BGE-M3) is meant to fill; this class truthfully exposes the
v1 embedding capabilities as a permanently-registered fallback.
"""
from __future__ import annotations

import logging

logger = logging.getLogger("v2.rag.v1_chroma")


class V1ChromaEmbedding:
    name = "v1_chroma"

    def __init__(self):
        self._fn = None
        self.available = False
        self.dim = 0
        try:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
            self._fn = DefaultEmbeddingFunction()
            probe = self._fn(["ping"])            # trigger model loading / probe dimension
            self.dim = int(len(probe[0]))
            self.available = True
        except Exception as e:                    # noqa: BLE001 - ONNX missing / model not cached -> available=False
            logger.warning("V1ChromaEmbedding 初始化失败(%s);retrieve_v2 将退 BM25-only", type(e).__name__)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.available or not texts:
            return []
        try:
            vecs = self._fn(list(texts))
            return [[float(x) for x in row] for row in vecs]
        except Exception as e:                    # noqa: BLE001 - runtime failure does not raise; left to registry / BM25 fallback
            logger.warning("V1ChromaEmbedding.embed 失败(%s)", type(e).__name__)
            return []
